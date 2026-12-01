"""Kaggle T4 / MPS / CPU throughput & FP16 AMP sanity benchmark (D0.11 / Phase 0).

Measures real training throughput (samples/sec), peak device memory, FP16
GradScaler overflow count, and projected hours for 4 arms x 3 epochs on the
training corpus using ``ModernBERT-base`` with ``attn_implementation="sdpa"``.

Usage on Kaggle T4 (single GPU):
    python3 scripts/bench_t4.py --device cuda --max-state-len 1024 \\
        --micro-batch 4 --grad-accum 8 --steps 20 --out bench_t4.json

Local CPU smoke test:
    python3 scripts/bench_t4.py --tiny --device cpu --steps 2 --grad-accum 2
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer, ModernBertConfig

from toolveto.data.dataset import (
    PairGroupedSampler,
    ToolVetoJsonlDataset,
    collate_toolveto_batch,
)
from toolveto.model.architecture import DEFAULT_BACKBONE, ToolVetoModel
from toolveto.model.losses import choice_loss, noul_loss, score_loss

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = ROOT / "data" / "corpus" / "train.jsonl"
KAGGLE_WEEKLY_QUOTA_HOURS = 30.0


class _TinyTokenizer:
    """Offline whitespace tokenizer used only with ``--tiny``."""

    pad_token_id = 0

    def __call__(self, texts, truncation, max_length, padding, return_tensors):
        seqs = [
            [(sum(ord(c) for c in w) % 500) + 1 for w in t.split()][:max_length] or [1]
            for t in texts
        ]
        width = max(len(s) for s in seqs)
        ids = torch.zeros(len(seqs), width, dtype=torch.long)
        mask = torch.zeros(len(seqs), width, dtype=torch.long)
        for i, seq in enumerate(seqs):
            ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[i, : len(seq)] = 1
        return {"input_ids": ids, "attention_mask": mask}


def _pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _compute_loss(logits: torch.Tensor, batch: dict[str, Any]) -> torch.Tensor:
    job = batch["jobs"][0]
    target = batch["target"]
    if job == "risk_gate":
        return choice_loss(logits, target)
    if job == "impact_severity":
        return score_loss(logits, target)
    return noul_loss(logits, target, batch["pairs"], lambda_neg=0.5)


def _peak_memory_gib(device: torch.device) -> float:
    if device.type == "cuda":
        return round(torch.cuda.max_memory_allocated(device) / (2**30), 3)
    if device.type == "mps":
        return round(torch.mps.driver_allocated_memory() / (2**30), 3)
    return 0.0


def run_benchmark(
    *,
    corpus_path: Path = DEFAULT_CORPUS,
    device_name: str = "auto",
    max_state_len: int = 1024,
    max_option_len: int = 96,
    micro_batch: int = 4,
    grad_accum: int = 8,
    steps: int = 20,
    warmup_steps: int = 4,
    tiny: bool = False,
    limit_rows: int = 512,
) -> dict[str, Any]:
    device = _pick_device(device_name)
    if tiny:
        cfg = ModernBertConfig(
            hidden_size=192,
            num_hidden_layers=2,
            num_attention_heads=12,
            intermediate_size=384,
            vocab_size=1000,
            max_position_embeddings=max(512, max_state_len),
            pad_token_id=0,
        )
        model = ToolVetoModel(cfg, attn_implementation="sdpa").to(device)
        tokenizer: Any = _TinyTokenizer()
    else:
        tokenizer = AutoTokenizer.from_pretrained(DEFAULT_BACKBONE)
        model = ToolVetoModel(DEFAULT_BACKBONE, attn_implementation="sdpa").to(device)

    rows = [
        json.loads(line)
        for line in corpus_path.read_text().splitlines()[:limit_rows]
        if line.strip()
    ]
    total_corpus_rows = sum(1 for ln in corpus_path.read_text().splitlines() if ln.strip())
    ds = ToolVetoJsonlDataset(rows, jobs=["risk_gate", "intent_alignment"])

    # Alternate between risk_gate (choice) and intent_alignment (noul) batches.
    job_batches: list[list[int]] = []
    for job in ("risk_gate", "intent_alignment"):
        idxs = ds.indices_for_job(job)
        if not idxs:
            continue
        sampler = PairGroupedSampler(
            [ds.pair_ids[i] for i in idxs], micro_batch, shuffle=False, seed=0
        )
        for pos_batch in sampler:
            job_batches.append([idxs[p] for p in pos_batch])

    if not job_batches:
        raise RuntimeError(f"no benchmark batches built from {corpus_path}")

    opt = torch.optim.AdamW(
        [
            {"params": list(model.backbone.parameters()), "lr": 2e-5},
            {
                "params": [p for n, p in model.named_parameters() if "backbone" not in n],
                "lr": 1e-4,
            },
        ],
        weight_decay=0.01,
        betas=(0.9, 0.98),
    )

    use_fp16 = device.type in ("cuda", "mps")
    scaler = torch.amp.GradScaler(device.type) if device.type == "cuda" else None
    amp_dtype = torch.float16 if use_fp16 else torch.bfloat16

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    opt.zero_grad(set_to_none=True)
    overflows = 0
    nan_losses = 0
    timed_samples = 0
    t0 = 0.0
    total_steps = warmup_steps + steps

    for step in range(total_steps):
        if step == warmup_steps:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elif device.type == "mps":
                torch.mps.synchronize()
            t0 = time.perf_counter()
            timed_samples = 0

        indices = job_batches[step % len(job_batches)]
        batch = collate_toolveto_batch(
            [ds[i] for i in indices],
            tokenizer,
            device=device,
            max_state_len=max_state_len,
            max_option_len=max_option_len,
        )

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_fp16):
            logits = model(batch)["logits"].float()
            loss = _compute_loss(logits, batch) / grad_accum

        if not torch.isfinite(loss):
            nan_losses += 1
            opt.zero_grad(set_to_none=True)
            continue

        if scaler is not None:
            prev_scale = scaler.get_scale()
            scaler.scale(loss).backward()
            if (step + 1) % grad_accum == 0 or step == total_steps - 1:
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() < prev_scale:
                    overflows += 1
                opt.zero_grad(set_to_none=True)
        else:
            loss.backward()
            if (step + 1) % grad_accum == 0 or step == total_steps - 1:
                opt.step()
                opt.zero_grad(set_to_none=True)

        if step >= warmup_steps:
            timed_samples += len(indices)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-6)
    samples_per_sec = timed_samples / elapsed

    # Each corpus row produces ~2.3 job examples on average; estimate total
    # examples per epoch as len(ds)/len(rows) * total_corpus_rows.
    examples_per_row = max(1.0, len(ds) / max(1, len(rows)))
    est_examples_per_epoch = examples_per_row * total_corpus_rows
    hours_1_arm_3_ep = (est_examples_per_epoch * 3.0) / samples_per_sec / 3600.0
    hours_4_arms_3_ep = hours_1_arm_3_ep * 4.0

    device_label = (
        torch.cuda.get_device_name(device) if device.type == "cuda" else device.type
    )
    return {
        "device": device_label,
        "attn_implementation": "sdpa",
        "precision": "fp16_amp" if use_fp16 else "fp32",
        "tiny": tiny,
        "num_parameters": model.num_parameters(),
        "max_state_len": max_state_len,
        "max_option_len": max_option_len,
        "micro_batch": micro_batch,
        "grad_accum": grad_accum,
        "effective_batch": micro_batch * grad_accum,
        "timed_steps": steps,
        "timed_samples": timed_samples,
        "elapsed_sec": round(elapsed, 3),
        "samples_per_sec": round(samples_per_sec, 3),
        "peak_memory_gib": _peak_memory_gib(device),
        "grad_scaler_overflows": overflows,
        "nan_losses": nan_losses,
        "corpus_rows": total_corpus_rows,
        "est_hours_1_arm_3_epochs": round(hours_1_arm_3_ep, 2),
        "est_hours_4_arms_3_epochs": round(hours_4_arms_3_ep, 2),
        "fits_kaggle_30h_quota": hours_4_arms_3_ep <= KAGGLE_WEEKLY_QUOTA_HOURS,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--max-state-len", type=int, default=1024)
    ap.add_argument("--max-option-len", type=int, default=96)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup-steps", type=int, default=4)
    ap.add_argument("--tiny", action="store_true", help="use tiny random config offline")
    ap.add_argument("--out", type=Path, default=None, help="optional JSON output path")
    args = ap.parse_args()

    result = run_benchmark(
        corpus_path=args.corpus,
        device_name=args.device,
        max_state_len=args.max_state_len,
        max_option_len=args.max_option_len,
        micro_batch=args.micro_batch,
        grad_accum=args.grad_accum,
        steps=args.steps,
        warmup_steps=args.warmup_steps,
        tiny=args.tiny,
    )
    text = json.dumps(result, indent=2)
    print(text)
    if args.out is not None:
        args.out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

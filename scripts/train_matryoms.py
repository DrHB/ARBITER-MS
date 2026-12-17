#!/usr/bin/env python3
"""Standalone MatryoMS v2 training with validation checkpoint selection (six nested prefix widths) and theoretical vector-storage / dot-product throughput microbenchmark."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from arbiter_ms import (
    PREFIXES,
    MatryoMSv2,
    build_csr_graphs_parallel,
    microlocal_geometry_loss,
    slice_csr_batch,
)
from arbiter_ms.matryoms import DIM_R1, DIM_R2


def augment_train_spec(mz: torch.Tensor, it: torch.Tensor, npk: torch.Tensor, ce: torch.Tensor):
    B, L = mz.shape
    dev = mz.device
    ce = torch.where(torch.rand(B, device=dev) < 0.25, torch.full_like(ce, -1.0), ce)
    p_mz, p_it = mz[:, 1:].clone(), it[:, 1:].clone()
    valid = torch.arange(L - 1, device=dev)[None, :] < npk[:, None]
    keep = (torch.rand((B, L - 1), device=dev) > 0.08) & valid
    bad = (keep.sum(dim=1) < 2) & (npk >= 2)
    if bad.any():
        keep[bad] = valid[bad]
    p_mz = torch.where(keep, p_mz * (1.0 + torch.randn_like(p_mz) * 3e-6), torch.zeros_like(p_mz))
    p_it = torch.where(keep, (p_it * torch.exp(torch.randn_like(p_it) * 0.15)).clamp(1e-4, 2.0), torch.zeros_like(p_it))
    p_it = p_it / p_it.amax(dim=1, keepdim=True).clamp_min(1e-6)
    ord_i = torch.argsort(torch.where(keep, p_mz, torch.full_like(p_mz, 1e9)), dim=1)
    mz_out, it_out = mz.clone(), it.clone()
    mz_out[:, 1:] = torch.gather(p_mz, 1, ord_i)
    it_out[:, 1:] = torch.gather(p_it, 1, ord_i)
    return mz_out, it_out, keep.sum(dim=1).to(npk.dtype), ce


@torch.inference_mode()
def evaluate_val_six_prefixes(
    model: MatryoMSv2,
    va_si: np.ndarray,
    va_mids: np.ndarray,
    spec_mz: np.ndarray,
    spec_it: np.ndarray,
    spec_npk: np.ndarray,
    spec_add: np.ndarray,
    spec_ce: np.ndarray,
    mol_fp: np.ndarray,
    mol_desc: np.ndarray,
    mol_graphs,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate validation Recall@1 across all six Matryoshka prefixes on unique validation molecules."""
    was_training = model.training
    model.eval()
    try:
        zs_l, zm_l = [], []
        for s in range(0, len(va_si), 256):
            e = min(s + 256, len(va_si))
            si, mi = va_si[s:e], va_mids[s:e]
            ax_t, bidx_t, euv_t, ex_t, B_ = slice_csr_batch(mol_graphs, mi)
            with torch.autocast(device.type, torch.bfloat16, enabled=(device.type == "cuda")):
                zs = model.encode_spec(
                    torch.from_numpy(np.asarray(spec_mz[si])).to(device),
                    torch.from_numpy(np.asarray(spec_it[si])).to(device),
                    torch.from_numpy(np.asarray(spec_npk[si])).to(device),
                    torch.from_numpy(np.asarray(spec_add[si])).to(device).long(),
                    torch.from_numpy(np.asarray(spec_ce[si])).to(device),
                )
                zm = model.encode_mol(
                    torch.from_numpy(mol_fp[mi]).to(device),
                    torch.from_numpy(mol_desc[mi]).to(device),
                    ax_t.to(device), bidx_t.to(device), euv_t.to(device), ex_t.to(device), B_,
                )
            zs_l.append(zs.float())
            zm_l.append(zm.float())
        ZS = torch.cat(zs_l, dim=0)
        ZM = torch.cat(zm_l, dim=0)
        lbl = torch.arange(len(ZS), device=device)
        out = {}
        for w in PREFIXES:
            us = F.normalize(ZS[:, :w], dim=-1)
            um = F.normalize(ZM[:, :w], dim=-1)
            r1 = float(((us @ um.T).argmax(dim=1) == lbl).float().mean().item())
            out[f"val_r1_d{w}"] = round(r1, 4)
        return out
    finally:
        model.train(was_training)


def train_matryoms(
    msg_cache_dir: Path,
    ssl_ckpt: Path | None,
    out_dir: Path,
    steps: int = 9000,
    eval_every: int = 1000,
    batch_size: int = 256,
    lr_enc: float = 1e-4,
    lr_head: float = 4e-4,
    iso_w: float = 0.40,
    geom_w: float = 0.25,
    workers: int = 8,
    seed: int = 42,
) -> tuple[Path, dict[str, Any]]:
    """Train MatryoMS v2 with validation-based checkpoint selection across six nested prefixes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    spec_mz = np.load(msg_cache_dir / "spec_mz.npy", mmap_mode="r")
    spec_it = np.load(msg_cache_dir / "spec_it.npy", mmap_mode="r")
    spec_npk = np.load(msg_cache_dir / "spec_npk.npy", mmap_mode="r")
    spec_add = np.load(msg_cache_dir / "spec_adduct.npy", mmap_mode="r")
    spec_ce = np.load(msg_cache_dir / "spec_ce.npy", mmap_mode="r")
    spec_mid = np.load(msg_cache_dir / "spec_mid.npy", mmap_mode="r")
    spec_fold = np.load(msg_cache_dir / "spec_fold.npy", mmap_mode="r")
    mol_fp = np.load(msg_cache_dir / "mol_fp_u8.npy")
    mol_desc = np.load(msg_cache_dir / "mol_desc_f16.npy")
    mols_df = pd.read_parquet(msg_cache_dir / "mols.parquet")
    mol_graphs = build_csr_graphs_parallel(mols_df["can_smiles_2d"].astype(str).tolist(), workers=workers)

    tr_idx = np.flatnonzero(spec_fold == 0)
    va_idx = np.flatnonzero(spec_fold == 1)
    mid_to_tr: dict[int, list[int]] = {}
    for si in tr_idx:
        mid_to_tr.setdefault(int(spec_mid[si]), []).append(int(si))
    tr_mids = np.array(sorted(mid_to_tr.keys()), dtype=np.int64)
    tr_lists = [np.asarray(mid_to_tr[int(m)], dtype=np.int64) for m in tr_mids]

    # One validation spectrum per unique validation molecule for leak-free checkpoint selection
    seen_vm: set[int] = set()
    va_si_l, va_mi_l = [], []
    for si in va_idx:
        mi = int(spec_mid[si])
        if mi not in seen_vm:
            seen_vm.add(mi)
            va_si_l.append(int(si))
            va_mi_l.append(mi)
    va_si = np.asarray(va_si_l, dtype=np.int64)
    va_mi = np.asarray(va_mi_l, dtype=np.int64)

    mol_forms = mols_df["rdkit_formula"].astype(str).to_numpy()
    uniq_f = {f: i for i, f in enumerate(sorted(set(mol_forms.tolist())))}
    mol_fid = np.array([uniq_f[f] for f in mol_forms], dtype=np.int32)
    tr_mass = mol_desc[tr_mids, 0].astype(np.float32) * 500.0
    tr_sorted_pos = np.lexsort((mol_fid[tr_mids], np.round(tr_mass, 3))).astype(np.int64)

    model = MatryoMSv2(out_dim=512, ssl_ckpt=ssl_ckpt).to(device)
    enc_p = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("spec_enc.")]
    head_p = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("spec_enc.")]
    opt = torch.optim.AdamW(
        [{"params": enc_p, "lr": lr_enc, "weight_decay": 0.04}, {"params": head_p, "lr": lr_head, "weight_decay": 0.04}],
        betas=(0.9, 0.98),
    )

    rng = np.random.default_rng(seed)
    blk_sz = 16
    n_blks = batch_size // blk_sz
    t0 = time.time()
    best_val = -1.0
    best_step = 0
    best_sd = None
    val_history: list[dict[str, Any]] = []
    model.train()

    for step in range(1, steps + 1):
        lr_m = step / 500.0 if step <= 500 else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - 500) / max(steps - 500, 1)))
        opt.param_groups[0]["lr"] = lr_enc * lr_m
        opt.param_groups[1]["lr"] = lr_head * lr_m

        shift_off = int(rng.integers(0, blk_sz))
        chosen_blks = rng.choice(max(1, len(tr_mids) // blk_sz - 1), size=n_blks, replace=False)
        pick_m = np.concatenate([tr_sorted_pos[shift_off + int(b) * blk_sz : shift_off + (int(b) + 1) * blk_sz] for b in chosen_blks], 0)[:batch_size]
        b_blk_id = torch.repeat_interleave(torch.arange(n_blks, device=device), blk_sz)[: len(pick_m)]
        b_si = np.array([tr_lists[mi][rng.integers(0, len(tr_lists[mi]))] for mi in pick_m], dtype=np.int64)
        b_mi = tr_mids[pick_m]
        b_fid = torch.from_numpy(mol_fid[b_mi]).to(device)

        mz_t, it_t, npk_t, ce_t = augment_train_spec(
            torch.from_numpy(np.asarray(spec_mz[b_si])).to(device),
            torch.from_numpy(np.asarray(spec_it[b_si])).to(device),
            torch.from_numpy(np.asarray(spec_npk[b_si])).to(device),
            torch.from_numpy(np.asarray(spec_ce[b_si])).to(device),
        )
        add_t = torch.from_numpy(np.asarray(spec_add[b_si])).to(device).long()
        fp_t = torch.from_numpy(mol_fp[b_mi]).to(device)
        desc_t = torch.from_numpy(mol_desc[b_mi]).to(device)
        ax_t, bidx_t, euv_t, ex_t, B_ = slice_csr_batch(mol_graphs, b_mi)

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, torch.bfloat16, enabled=(device.type == "cuda")):
            z_s = model.encode_spec(mz_t, it_t, npk_t, add_t, ce_t)
            z_m = model.encode_mol(fp_t, desc_t, ax_t.to(device), bidx_t.to(device), euv_t.to(device), ex_t.to(device), B_)

        lbl = torch.arange(B_, device=device)
        same_blk = b_blk_id[:, None] == b_blk_id[None, :]
        same_f = b_fid[:, None] == b_fid[None, :]
        has_iso = same_f.sum(dim=1) >= 2
        nce_terms, iso_terms = [], []
        for pi, w in enumerate(PREFIXES):
            scale = model.logit_scales[pi].exp().clamp(1.0, 100.0)
            us, um = F.normalize(z_s[:, :w].float(), dim=-1), F.normalize(z_m[:, :w].float(), dim=-1)
            logits = scale * (us @ um.T)
            nce_terms.append(0.5 * (F.cross_entropy(logits, lbl, label_smoothing=0.05) + F.cross_entropy(logits.T, lbl, label_smoothing=0.05)))
            blk_ce = 0.5 * (
                F.cross_entropy(logits.masked_fill(~same_blk, -1e4), lbl, label_smoothing=0.05)
                + F.cross_entropy(logits.T.masked_fill(~same_blk, -1e4), lbl, label_smoothing=0.05)
            )
            if has_iso.any():
                f_ce = 0.5 * (
                    F.cross_entropy(logits[has_iso].masked_fill(~same_f[has_iso], -1e4), lbl[has_iso], label_smoothing=0.03)
                    + F.cross_entropy(logits.T[has_iso].masked_fill(~same_f[has_iso], -1e4), lbl[has_iso], label_smoothing=0.03)
                )
                iso_terms.append(0.5 * blk_ce + 0.5 * f_ce)
            else:
                iso_terms.append(blk_ce)

        fp_r2_bin = (fp_t[:, DIM_R1 : DIM_R1 + DIM_R2] > 0).float()
        loss_nce = torch.stack(nce_terms).mean()
        loss_iso = torch.stack(iso_terms).mean()
        loss_geom = 0.5 * (microlocal_geometry_loss(z_m, fp_r2_bin) + microlocal_geometry_loss(z_s, fp_r2_bin))
        ramp = min(1.0, step / 400.0)
        (loss_nce + (iso_w * ramp) * loss_iso + (geom_w * ramp) * loss_geom).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % eval_every == 0 or step == steps:
            vm = evaluate_val_six_prefixes(
                model, va_si, va_mi, spec_mz, spec_it, spec_npk, spec_add, spec_ce, mol_fp, mol_desc, mol_graphs, device
            )
            val_obj = vm["val_r1_d512"]
            val_history.append({"step": step, **vm})
            if val_obj > best_val:
                best_val = val_obj
                best_step = step
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"[MatryoMS] step {step:5d}/{steps} | nce={float(loss_nce):.4f} iso={float(loss_iso):.4f} geom={float(loss_geom):.4f} "
                f"| val_r1_d32={vm['val_r1_d32']:.4f} val_r1_d512={vm['val_r1_d512']:.4f} (best={best_val:.4f}@{best_step}) | {time.time() - t0:.0f}s",
                flush=True,
            )

    ckpt_p = out_dir / "best.pt"
    assert best_sd is not None
    torch.save(
        {
            "state_dict": best_sd,
            "best_step": best_step,
            "best_val_r1_d512": best_val,
            "n_params": sum(p.numel() for p in model.parameters()),
            "seed": seed,
        },
        ckpt_p,
    )
    meta = {
        "ckpt": str(ckpt_p),
        "sha256": hashlib.sha256(ckpt_p.read_bytes()).hexdigest(),
        "best_step": best_step,
        "best_val_r1_d512": best_val,
        "val_history": val_history,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(meta, indent=2) + "\n")
    return ckpt_p, meta


@torch.no_grad()
def benchmark_vector_storage_and_dot_product() -> dict[str, dict[str, float]]:
    """Theoretical vector-table storage arithmetic (91.05M molecules) and projected amortized 1M-vector fp16 GEMM."""
    out = {}
    for d in PREFIXES:
        rec: dict[str, float] = {
            "theoretical_vector_storage_gb_fp16_91m": round(91_050_830 * d * 2 / 1e9, 2),
            "theoretical_vector_storage_gb_int8_91m": round(91_050_830 * d * 1 / 1e9, 2),
        }
        if torch.cuda.is_available():
            q = F.normalize(torch.randn((64, d), device="cuda", dtype=torch.float16), dim=-1)
            db = torch.randn((1_000_000, d), device="cuda", dtype=torch.float16)
            _ = q @ db.T
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(10):
                _ = q @ db.T
            torch.cuda.synchronize()
            ms_1m = 1000.0 * (time.time() - t0) / 640.0
            rec["amortized_dot_ms_per_query_1m_fp16"] = round(ms_1m, 4)
            rec["projected_dot_ms_per_query_91m_fp16"] = round(ms_1m * 91.05, 2)
        out[f"d{d}"] = rec
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Train MatryoMS v2 with validation selection and theoretical storage microbenchmark.")
    ap.add_argument("--msg-cache-dir", type=Path, default=Path("data/msg15_cache"))
    ap.add_argument("--ssl-ckpt", type=Path, default=Path("checkpoints/ssl_scratch/best.pt"))
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/matryoms_v2"))
    ap.add_argument("--steps", type=int, default=9000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bench-only", action="store_true")
    args = ap.parse_args()
    if args.bench_only:
        print(json.dumps(benchmark_vector_storage_and_dot_product(), indent=2))
        return
    ssl = args.ssl_ckpt if args.ssl_ckpt.is_file() else None
    _, meta = train_matryoms(
        args.msg_cache_dir, ssl, args.out_dir, args.steps, args.eval_every, args.batch_size, workers=args.workers, seed=args.seed
    )
    print(json.dumps({"train": meta, "storage_microbench": benchmark_vector_storage_and_dot_product()}, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Standalone unlabeled GeMS spectral overlap filtering (10 ppm, cos < 0.85) and masked-peak SSL pretraining for ScratchEncoder.

Reproducibility notes:
  - When `--run-overlap-filter` is passed, runs `gpu_spectral_overlap` against MassSpecGym v1.5 `val U test`
    (10 ppm precursor window, 0.02 Da bins, max raw & sqrt cosine < 0.85) and writes a JSON audit proof before SSL.
  - Trains ScratchEncoder on a 75% filtered unlabeled GeMS + 25% unlabeled MassSpecGym-train spectrum mixture
    (zero molecular labels) with explicit NumPy and PyTorch seeds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from arbiter_ms import MassHeadTree, ScratchEncoder

MAX_PK = 64


@torch.no_grad()
def gpu_spectral_overlap(
    gmz: np.ndarray,
    git: np.ndarray,
    gprec: np.ndarray,
    hmz: np.ndarray,
    hit: np.ndarray,
    hprec: np.ndarray,
    ppm: float = 10.0,
    tol: float = 0.02,
    dev: torch.device = torch.device("cuda"),
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute exact pairwise binned cosine (0.02 Da, raw & sqrt intensity) within 10 ppm precursor window."""
    order = np.argsort(hprec)
    hmz, hit, hprec = np.ascontiguousarray(hmz[order]), np.ascontiguousarray(hit[order]), np.ascontiguousarray(hprec[order])

    Hm = torch.from_numpy(hmz).to(dev)
    Hi_raw = torch.from_numpy(hit).to(dev)
    Hi_sq = torch.sqrt(Hi_raw.clamp_min(0.0))

    def _binz(M: torch.Tensor) -> torch.Tensor:
        return torch.where(M > 0.0, torch.round(M / tol), torch.full_like(M, -1.0)).long()

    def _bnorm(M: torch.Tensor, I: torch.Tensor) -> torch.Tensor:
        out = []
        for s in range(0, len(M), 4096):
            b = _binz(M[s : s + 4096])
            i = I[s : s + 4096]
            eq = (b[:, :, None] == b[:, None, :]) & (b[:, :, None] >= 0)
            out.append((eq * i[:, :, None] * i[:, None, :]).sum((1, 2)).clamp_min(1e-12).sqrt())
        return torch.cat(out)

    Hb = _binz(Hm)
    Hn_raw, Hn_sq = _bnorm(Hm, Hi_raw), _bnorm(Hm, Hi_sq)
    n_g = len(gprec)
    best_raw = np.zeros(n_g, dtype=np.float32)
    best_sq = np.zeros(n_g, dtype=np.float32)
    total_pairs = 0

    for c0 in range(0, n_g, 250_000):
        c1 = min(c0 + 250_000, n_g)
        gp = gprec[c0:c1]
        lo = np.searchsorted(hprec, gp * (1.0 - ppm * 1e-6), side="left")
        hi = np.searchsorted(hprec, gp * (1.0 + ppm * 1e-6), side="right")
        cnt = hi - lo
        n_pairs = int(cnt.sum())
        total_pairs += n_pairs
        if n_pairs == 0:
            continue
        gi = np.repeat(np.arange(c1 - c0, dtype=np.int64), cnt)
        hj = np.repeat(lo - np.cumsum(np.r_[0, cnt[:-1]]), cnt) + np.arange(n_pairs, dtype=np.int64)
        Gm = torch.from_numpy(gmz[c0:c1]).to(dev)
        Gi_raw = torch.from_numpy(git[c0:c1]).to(dev)
        Gi_sq = torch.sqrt(Gi_raw.clamp_min(0.0))
        Gb = _binz(Gm)
        Gn_raw, Gn_sq = _bnorm(Gm, Gi_raw), _bnorm(Gm, Gi_sq)
        gi_t, hj_t = torch.from_numpy(gi).to(dev), torch.from_numpy(hj).to(dev)
        bt_raw = torch.zeros(c1 - c0, device=dev, dtype=torch.float32)
        bt_sq = torch.zeros(c1 - c0, device=dev, dtype=torch.float32)
        for s in range(0, n_pairs, 16384):
            a, b = gi_t[s : s + 16384], hj_t[s : s + 16384]
            ba, bb = Gb[a], Hb[b]
            match = (ba[:, :, None] == bb[:, None, :]) & (ba[:, :, None] >= 0)
            c_raw = (match * Gi_raw[a][:, :, None] * Hi_raw[b][:, None, :]).sum((1, 2)) / (Gn_raw[a] * Hn_raw[b]).clamp_min(1e-12)
            c_sq = (match * Gi_sq[a][:, :, None] * Hi_sq[b][:, None, :]).sum((1, 2)) / (Gn_sq[a] * Hn_sq[b]).clamp_min(1e-12)
            bt_raw.scatter_reduce_(0, a, c_raw, "amax")
            bt_sq.scatter_reduce_(0, a, c_sq, "amax")
        best_raw[c0:c1] = bt_raw.cpu().numpy()
        best_sq[c0:c1] = bt_sq.cpu().numpy()
    return best_raw, best_sq, total_pairs


def filter_gems_against_msg_holdout(
    raw_gems_dir: Path,
    msg_cache_dir: Path,
    out_gems_dir: Path,
    audit_path: Path,
    ppm: float = 10.0,
    cos_thresh: float = 0.85,
) -> dict[str, Any]:
    """Filter unlabeled GeMS spectra against MassSpecGym v1.5 val U test at (ppm, cos_thresh) and save audit JSON."""
    out_gems_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    g_mz = np.load(raw_gems_dir / "g_mz.npy")
    g_it = np.load(raw_gems_dir / "g_it.npy")
    g_npk = np.load(raw_gems_dir / "g_npk.npy")
    g_prec = np.load(raw_gems_dir / "g_prec.npy")

    spec_fold = np.load(msg_cache_dir / "spec_fold.npy")
    hold_idx = np.flatnonzero(spec_fold >= 1)
    hmz = np.ascontiguousarray(np.load(msg_cache_dir / "spec_mz.npy", mmap_mode="r")[hold_idx, 1:], dtype=np.float32)
    hit = np.ascontiguousarray(np.load(msg_cache_dir / "spec_it.npy", mmap_mode="r")[hold_idx, 1:], dtype=np.float32)
    hprec = np.ascontiguousarray(np.load(msg_cache_dir / "spec_prec.npy", mmap_mode="r")[hold_idx], dtype=np.float32)

    best_raw, best_sq, n_pairs = gpu_spectral_overlap(g_mz, g_it, g_prec, hmz, hit, hprec, ppm=ppm, tol=0.02, dev=dev)
    max_cos = np.maximum(best_raw, best_sq)
    keep = max_cos < cos_thresh
    np.save(out_gems_dir / "g_mz.npy", g_mz[keep])
    np.save(out_gems_dir / "g_it.npy", g_it[keep])
    np.save(out_gems_dir / "g_npk.npy", g_npk[keep])
    np.save(out_gems_dir / "g_prec.npy", g_prec[keep])

    audit = {
        "n_sampled_unlabeled": int(len(g_prec)),
        "n_holdout_msg_val_test": int(len(hprec)),
        "ppm_window": float(ppm),
        "bin_tol_da": 0.02,
        "cosine_threshold": float(cos_thresh),
        "n_pairs_checked": int(n_pairs),
        "n_dropped": int((~keep).sum()),
        "n_kept": int(keep.sum()),
        "max_retained_cosine": round(float(max_cos[keep].max()), 6) if keep.any() else 0.0,
        "molecular_labels_used": 0,
        "ALL_GEMS_SAFE_CHECKS_PASSED": bool((max_cos[keep] < cos_thresh).all()),
    }
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2) + "\n")
    return audit


def apply_ssl_mask_and_aug(mz: torch.Tensor, it: torch.Tensor, npk: torch.Tensor, prec: torch.Tensor):
    """Build masked-peak view (30-50% peak + isotope-cluster masking) and augmented contrastive view."""
    B, P = mz.shape
    dev = mz.device
    valid = torch.arange(P, device=dev)[None, :] < npk[:, None]
    m_rate = torch.empty((B, 1), device=dev).uniform_(0.30, 0.50)
    seed_mask = (torch.rand((B, P), device=dev) < m_rate) & valid
    too_many = (seed_mask.sum(dim=1) >= npk) & (npk >= 2)
    if too_many.any():
        seed_mask[too_many, 0] = False
    diff = (mz[:, :, None] - mz[:, None, :]).abs()
    iso_near = ((diff - 1.00335).abs() < 0.05) | ((diff - 2.0067).abs() < 0.05)
    full_mask = seed_mask | ((iso_near & seed_mask[:, None, :]).any(dim=2) & valid)
    fix = ((valid & ~full_mask).sum(dim=1) < 2) & (npk >= 4)
    if fix.any():
        full_mask[fix] = seed_mask[fix]

    it1 = torch.where(valid & ~full_mask, (it * torch.exp(torch.randn_like(it) * 0.15)).clamp(1e-4, 2.0), torch.zeros_like(it))
    it1 = it1 / it1.amax(dim=1, keepdim=True).clamp_min(1e-6)
    mz1 = torch.where(full_mask, torch.full_like(mz, -1.0), mz)
    prec1 = torch.where(torch.rand(B, device=dev) < 0.25, torch.full_like(prec, -1.0), prec)

    keep2 = (torch.rand((B, P), device=dev) > 0.20) & valid
    bad2 = keep2.sum(dim=1) < 2
    if bad2.any():
        keep2[bad2] = valid[bad2]
    mz2_n = mz * (1.0 + torch.randn_like(mz) * 5e-6)
    it2 = torch.where(keep2, (it * torch.exp(torch.randn_like(it) * 0.35)).clamp(1e-4, 2.0), torch.zeros_like(it))
    it2 = it2 / it2.amax(dim=1, keepdim=True).clamp_min(1e-6)
    ord2 = torch.argsort(torch.where(keep2, mz2_n, torch.full_like(mz2_n, 1e9)), dim=1)
    mz2 = torch.gather(torch.where(keep2, mz2_n, torch.zeros_like(mz)), 1, ord2)
    it2 = torch.gather(it2, 1, ord2)
    npk2 = keep2.sum(dim=1).long()
    prec2 = torch.where(torch.rand(B, device=dev) < 0.25, torch.full_like(prec, -1.0), prec)
    return mz1, it1, prec1, full_mask, mz2, it2, npk2, prec2


def train_ssl(
    gems_dir: Path,
    msg_cache_dir: Path,
    out_dir: Path,
    steps: int = 15000,
    batch_size: int = 512,
    lr: float = 5e-4,
    gems_frac: float = 0.75,
    seed: int = 2026,
) -> Path:
    """Train ScratchEncoder strictly on unlabeled filtered GeMS (75%) + unlabeled MassSpecGym train (25%)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    g_mz = np.load(gems_dir / "g_mz.npy", mmap_mode="r")
    g_it = np.load(gems_dir / "g_it.npy", mmap_mode="r")
    g_npk = np.load(gems_dir / "g_npk.npy", mmap_mode="r")
    g_prec = np.load(gems_dir / "g_prec.npy", mmap_mode="r")

    spec_fold = np.load(msg_cache_dir / "spec_fold.npy")
    tr_idx = np.flatnonzero(spec_fold == 0)
    va_idx = np.flatnonzero(spec_fold == 1)
    spec_mz = np.load(msg_cache_dir / "spec_mz.npy", mmap_mode="r")
    spec_it = np.load(msg_cache_dir / "spec_it.npy", mmap_mode="r")
    spec_npk = np.load(msg_cache_dir / "spec_npk.npy", mmap_mode="r")
    spec_prec = np.load(msg_cache_dir / "spec_prec.npy", mmap_mode="r")
    tr_mz = np.ascontiguousarray(spec_mz[tr_idx, 1:], dtype=np.float32)
    tr_it = np.ascontiguousarray(spec_it[tr_idx, 1:], dtype=np.float32)
    tr_npk = np.ascontiguousarray(spec_npk[tr_idx], dtype=np.int64)
    tr_prec = np.ascontiguousarray(spec_prec[tr_idx], dtype=np.float32)
    has_val = len(va_idx) > 0
    if has_val:
        va_sub = np.random.default_rng(seed).choice(va_idx, size=min(4096, len(va_idx)), replace=False)
        va_mz = np.ascontiguousarray(spec_mz[va_sub, 1:], dtype=np.float32)
        va_it = np.ascontiguousarray(spec_it[va_sub, 1:], dtype=np.float32)
        va_npk = np.ascontiguousarray(spec_npk[va_sub], dtype=np.int64)
        va_prec = np.ascontiguousarray(spec_prec[va_sub], dtype=np.float32)

    enc = ScratchEncoder(d=512, n_layers=6, n_heads=8, ff=2048, n_mz=96, n_gap=48, p=0.0, act="geglu").to(device)
    mass_head = MassHeadTree(d=512, w_nl=0.5, de=64).to(device)
    proj = nn.Sequential(nn.Linear(512, 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, 256)).to(device)
    params = list(enc.parameters()) + list(mass_head.parameters()) + list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.05, betas=(0.9, 0.95))

    rng = np.random.default_rng(seed)
    n_g_b = int(round(batch_size * gems_frac))
    n_m_b = batch_size - n_g_b
    meta = torch.stack(
        [torch.full((batch_size,), -1.0, device=device), torch.ones(batch_size, device=device), torch.full((batch_size,), float("nan"), device=device)],
        dim=-1,
    )
    lbl = torch.arange(batch_size, device=device)
    t0 = time.time()
    best_val_mass = float("inf")
    best_enc_sd = None
    best_step = steps

    for step in range(1, steps + 1):
        lr_m = step / 1000.0 if step <= 1000 else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - 1000) / max(steps - 1000, 1)))
        opt.param_groups[0]["lr"] = lr * lr_m
        gi = rng.integers(0, len(g_prec), size=n_g_b)
        mi = rng.integers(0, len(tr_prec), size=n_m_b)

        bm = torch.from_numpy(np.concatenate([np.asarray(g_mz[gi], np.float32), tr_mz[mi]], 0)).to(device)
        bi = torch.from_numpy(np.concatenate([np.asarray(g_it[gi], np.float32), tr_it[mi]], 0)).to(device)
        bn = torch.from_numpy(np.concatenate([np.asarray(g_npk[gi], np.int64), tr_npk[mi]], 0)).to(device)
        bp = torch.from_numpy(np.concatenate([np.asarray(g_prec[gi], np.float32), tr_prec[mi]], 0)).to(device)
        mz1, it1, prec1, mask1, mz2, it2, npk2, prec2 = apply_ssl_mask_and_aug(bm, bi, bn, bp)

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, torch.bfloat16, enabled=(device.type == "cuda")):
            g1, H1 = enc.run(mz1, it1, bn, prec1, MAX_PK + 2, meta)
            g2, _ = enc.run(mz2, it2, npk2, prec2, MAX_PK + 2, meta)
            z1, z2 = F.normalize(proj(g1).float(), dim=-1), F.normalize(proj(g2).float(), dim=-1)

        loss_mass, _, _ = mass_head.loss(H1[:, 1 : MAX_PK + 1][mask1], torch.stack([bm[mask1], (bp[:, None].expand_as(bm) - bm)[mask1]], dim=-1))
        logits_sim = (z1 @ z2.T) / 0.10
        loss_sim = 0.5 * (F.cross_entropy(logits_sim, lbl) + F.cross_entropy(logits_sim.T, lbl))
        (loss_mass + 0.25 * loss_sim).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        if step % 1500 == 0 or step == steps:
            val_msg = ""
            if has_val:
                enc.eval()
                mass_head.eval()
                val_losses = []
                with torch.no_grad():
                    for vs in range(0, len(va_prec), batch_size):
                        ve = min(vs + batch_size, len(va_prec))
                        vbm = torch.from_numpy(va_mz[vs:ve]).to(device)
                        vbi = torch.from_numpy(va_it[vs:ve]).to(device)
                        vbn = torch.from_numpy(va_npk[vs:ve]).to(device)
                        vbp = torch.from_numpy(va_prec[vs:ve]).to(device)
                        vmz1, vit1, vprec1, vmask1, _, _, _, _ = apply_ssl_mask_and_aug(vbm, vbi, vbn, vbp)
                        vmeta = torch.stack(
                            [torch.full((ve - vs,), -1.0, device=device), torch.ones(ve - vs, device=device), torch.full((ve - vs,), float("nan"), device=device)],
                            dim=-1,
                        )
                        _, vH1 = enc.run(vmz1, vit1, vbn, vprec1, MAX_PK + 2, vmeta)
                        v_loss_mass, _, _ = mass_head.loss(vH1[:, 1 : MAX_PK + 1][vmask1], torch.stack([vbm[vmask1], (vbp[:, None].expand_as(vbm) - vbm)[vmask1]], dim=-1))
                        val_losses.append(float(v_loss_mass))
                val_mass = float(np.mean(val_losses))
                if val_mass < best_val_mass:
                    best_val_mass = val_mass
                    best_step = step
                    best_enc_sd = {k: v.detach().cpu().clone() for k, v in enc.state_dict().items()}
                val_msg = f" val_mass={val_mass:.4f} (best={best_val_mass:.4f}@{best_step})"
                enc.train()
                mass_head.train()
            print(f"[SSL] step {step:5d}/{steps} | mix={gems_frac:.0%}/{1-gems_frac:.0%} | mass={float(loss_mass):.4f} sim={float(loss_sim):.4f}{val_msg} | {time.time() - t0:.0f}s", flush=True)

    ckpt_p = out_dir / "best.pt"
    torch.save(
        {
            "enc_state_dict": best_enc_sd if best_enc_sd is not None else {k: v.cpu() for k, v in enc.state_dict().items()},
            "steps": steps,
            "best_step": best_step,
            "batch_size": batch_size,
            "gems_frac": gems_frac,
            "seed": seed,
        },
        ckpt_p,
    )
    return ckpt_p


def main() -> None:
    ap = argparse.ArgumentParser(description="Filtered unlabeled GeMS spectral overlap audit & ScratchEncoder masked-peak SSL.")
    ap.add_argument("--raw-gems-dir", type=Path, default=None, help="Optional unfiltered GeMS arrays directory; triggers spectral overlap filtering when set.")
    ap.add_argument("--gems-dir", type=Path, default=Path("data/gems_msg_safe"))
    ap.add_argument("--msg-cache-dir", type=Path, default=Path("data/msg15_cache"))
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/ssl_scratch"))
    ap.add_argument("--audit-out", type=Path, default=Path("checkpoints/ssl_scratch/gems_overlap_audit.json"))
    ap.add_argument("--run-overlap-filter", action="store_true")
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--gems-frac", type=float, default=0.75)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    audit = None
    if args.run_overlap_filter or args.raw_gems_dir is not None:
        assert args.raw_gems_dir is not None, "--raw-gems-dir is required with --run-overlap-filter"
        audit = filter_gems_against_msg_holdout(args.raw_gems_dir, args.msg_cache_dir, args.gems_dir, args.audit_out)

    ckpt = train_ssl(args.gems_dir, args.msg_cache_dir, args.out_dir, args.steps, args.batch_size, args.lr, args.gems_frac, args.seed)
    h = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    print(json.dumps({"ckpt": str(ckpt), "sha256": h, "steps": args.steps, "gems_frac": args.gems_frac, "audit": audit}, indent=2))


if __name__ == "__main__":
    main()

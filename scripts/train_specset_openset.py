#!/usr/bin/env python3
"""Standalone SpecSet 2D Peak x Candidate open-set arbitration training, ablation, prospective dev-set Platt + Saerens EM, and clean-checkout smoke test."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from arbiter_ms.specset import (
    N_OBS_PK,
    N_TOT_PK,
    PK_FEAT_DIM,
    PointwiseMLP,
    Set1DTransformer,
    SpecSetScratch,
    augment_bag_features,
    build_peak_cand_matrix,
    predict_logits_eval,
    prospective_platt_em_sweep,
)

K_BAG = 16


def score_margin_features(X_in: np.ndarray, f_raw: int, cand_mask: np.ndarray) -> np.ndarray:
    """Top-1, top1-top2 margin, within-bag z-max, and spread of equal-averaged standardized channels."""
    N = len(X_in)
    out = np.zeros((N, 4), dtype=np.float32)
    base = X_in[:, :, :f_raw].mean(axis=-1)
    for i in range(N):
        vi = np.flatnonzero(cand_mask[i])
        if len(vi) == 0:
            out[i] = [-6.0, 0.0, 0.0, 0.0]
        elif len(vi) == 1:
            out[i] = [float(base[i, vi[0]]), 0.0, 0.0, 0.0]
        else:
            sv = np.sort(base[i, vi])[::-1]
            mu = float(sv.mean())
            sd = float(sv.std()) + 1e-5
            out[i] = [float(sv[0]), float(sv[0] - sv[1]), float((sv[0] - mu) / sd), sd]
    return out


def compute_openset_summary(is_withheld: np.ndarray, p_none: np.ndarray) -> dict[str, float]:
    y = is_withheld.astype(np.int32)
    s = np.nan_to_num(p_none.astype(np.float64), nan=0.5)
    fpr, tpr, _ = roc_curve(y, s)
    fpr95 = float(fpr[min(int(np.searchsorted(tpr, 0.95)), len(fpr) - 1)])
    ord_c = np.argsort(s, kind="mergesort")
    y_ord = y[ord_c].astype(np.float64)
    aurc = float((np.cumsum(y_ord) / np.arange(1, len(y_ord) + 1)).mean())
    return {
        "auroc": round(float(roc_auc_score(y, s)), 4),
        "ap": round(float(average_precision_score(y, s)), 4),
        "fpr_at_95_tpr": round(fpr95, 4),
        "retained_present_at_95_recall": round(1.0 - fpr95, 4),
        "aurc_withheld": round(aurc, 4),
    }


def train_arbitrator(
    net: nn.Module,
    X_tr_cl: np.ndarray,
    P_tr_cl: np.ndarray,
    M_tr_cl: np.ndarray,
    y_tr_cl: np.ndarray,
    X_tr_op: np.ndarray,
    P_tr_op: np.ndarray,
    M_tr_op: np.ndarray,
    X_sel_cl: np.ndarray,
    P_sel_cl: np.ndarray,
    M_sel_cl: np.ndarray,
    y_sel_cl: np.ndarray,
    X_sel_op: np.ndarray,
    P_sel_op: np.ndarray,
    M_sel_op: np.ndarray,
    steps: int = 1800,
    batch_size: int = 64,
    seed: int = 42,
) -> nn.Module:
    """Train masked open-set arbitrator with random slot permutations and held-out validation selection."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    net = net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.02)
    rng = np.random.default_rng(seed)
    valid_cl = np.flatnonzero(y_tr_cl < K_BAG)
    valid_op = np.flatnonzero(M_tr_op.sum(axis=1) >= 1)
    sel_y = np.concatenate([np.zeros(len(X_sel_cl), dtype=np.int32), np.ones(len(X_sel_op), dtype=np.int32)])

    best_obj, best_sd = -1e9, None
    net.train()
    for step in range(1, steps + 1):
        cos_decay = 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(steps - 1, 1)))
        opt.param_groups[0]["lr"] = 1e-5 + (3e-4 - 1e-5) * cos_decay
        n_op = int(round(batch_size * 0.45))
        n_cl = batch_size - n_op
        bi_cl = rng.choice(valid_cl, size=n_cl, replace=True)
        bi_op = rng.choice(valid_op, size=n_op, replace=True)
        xb = np.concatenate([X_tr_cl[bi_cl], X_tr_op[bi_op]], axis=0).copy()
        pb = np.concatenate([P_tr_cl[bi_cl], P_tr_op[bi_op]], axis=0).copy()
        mb = np.concatenate([M_tr_cl[bi_cl], M_tr_op[bi_op]], axis=0).copy()
        yb = np.concatenate([y_tr_cl[bi_cl], np.full(n_op, K_BAG, dtype=np.int64)], axis=0)
        for bi in range(batch_size):
            perm = rng.permutation(K_BAG)
            xb[bi], pb[bi], mb[bi] = xb[bi, perm], pb[bi, perm], mb[bi, perm]
            if yb[bi] < K_BAG:
                yb[bi] = int(np.flatnonzero(perm == yb[bi])[0])

        xt = torch.from_numpy(xb).to(device)
        pt = torch.from_numpy(pb).to(device)
        mt = torch.from_numpy(mb).to(device)
        yt = torch.from_numpy(yb).to(device)
        is_open = (yt == K_BAG).float()

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, torch.bfloat16, enabled=(device.type == "cuda")):
            lg = net(xt, pt, mt)
            valid_cls = torch.cat([mt, torch.ones((len(mt), 1), dtype=torch.bool, device=device)], dim=1)
            n_vcls = valid_cls.sum(dim=1, keepdim=True).float()
            log_p = F.log_softmax(lg.masked_fill(~valid_cls, -1e9), dim=-1)
            smooth_t = torch.where(valid_cls, torch.full_like(log_p, 0.03) / n_vcls, torch.zeros_like(log_p))
            smooth_t.scatter_add_(1, yt[:, None], torch.full((len(yt), 1), 0.97, device=device))
            loss_ce = -(smooth_t * torch.where(valid_cls, log_p, torch.zeros_like(log_p))).sum(dim=-1).mean()
            lse_c = torch.logsumexp(lg[:, :K_BAG].masked_fill(~mt, -1e9), dim=-1)
            loss_bin = F.binary_cross_entropy_with_logits(lg[:, K_BAG] - lse_c, is_open)
            (loss_ce + 0.55 * loss_bin).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()

        if step % 100 == 0 or step == steps:
            lg_c = predict_logits_eval(net, X_sel_cl, P_sel_cl, M_sel_cl, device=device, use_bf16=(device.type == "cuda"))
            lg_o = predict_logits_eval(net, X_sel_op, P_sel_op, M_sel_op, device=device, use_bf16=(device.type == "cuda"))
            val_h1 = float(((y_sel_cl < K_BAG) & (lg_c[:, :K_BAG].argmax(axis=1) == y_sel_cl)).mean())
            p_c = np.exp(lg_c - lg_c.max(1, keepdims=True)); p_c = (p_c / p_c.sum(1, keepdims=True))[:, K_BAG]
            p_o = np.exp(lg_o - lg_o.max(1, keepdims=True)); p_o = (p_o / p_o.sum(1, keepdims=True))[:, K_BAG]
            obj = 0.5 * val_h1 + 0.5 * float(roc_auc_score(sel_y, np.concatenate([p_c, p_o])))
            if obj > best_obj:
                best_obj = obj
                best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    if best_sd is not None:
        net.load_state_dict(best_sd)
    net.eval()
    assert all(not m.training for m in net.modules())
    return net


def run_ablation(bags_npz: Path, out_dir: Path, steps: int = 1800, batch_size: int = 64, seed: int = 42) -> dict[str, Any]:
    """Run full 6-model masked open-set ablation with prospective dev-set Platt + unlabeled Saerens EM."""
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z = np.load(bags_npz, allow_pickle=True)
    va_cl_raw, va_cl_pk, va_cl_y = z["va_cl_raw"], z["va_cl_pk"], z["va_cl_y"]
    va_op_raw, va_op_pk = z["va_op_raw"], z["va_op_pk"]
    va_cl_cm = z["va_cl_cm"] if "va_cl_cm" in z.files else np.ones(va_cl_raw.shape[:2], dtype=bool)
    va_op_cm = z["va_op_cm"] if "va_op_cm" in z.files else np.ones(va_op_raw.shape[:2], dtype=bool)
    te_raw, te_pk, te_y = z["te_raw"], z["te_pk"], z["te_y"]
    te_cm = z["te_cm"] if "te_cm" in z.files else np.ones(te_raw.shape[:2], dtype=bool)
    te_os_raw, te_os_pk, te_is_wh = z["te_os_raw"], z["te_os_pk"], z["te_is_novel"]
    te_os_cm = z["te_os_cm"] if "te_os_cm" in z.files else np.ones(te_os_raw.shape[:2], dtype=bool)

    # Split validation into 60% train / 20% select / 20% frozen calibration by connectivity group when available
    n_v = len(va_cl_raw)
    if "va_ik14" in z.files:
        va_ik14 = np.asarray(z["va_ik14"]).astype(str)
        uniq_groups = np.unique(va_ik14)
        rng_split = np.random.default_rng(seed)
        perm_groups = rng_split.permutation(uniq_groups)
        g_tr_end = int(round(0.60 * len(perm_groups)))
        g_sel_end = int(round(0.80 * len(perm_groups)))
        tr_groups = set(perm_groups[:g_tr_end].tolist())
        sel_groups = set(perm_groups[g_tr_end:g_sel_end].tolist())
        cal_groups = set(perm_groups[g_sel_end:].tolist())
        idx_tr = np.flatnonzero(np.isin(va_ik14, list(tr_groups)))
        idx_sel = np.flatnonzero(np.isin(va_ik14, list(sel_groups)))
        idx_cal = np.flatnonzero(np.isin(va_ik14, list(cal_groups)))
    else:
        n_tr, n_sel = int(round(0.60 * n_v)), int(round(0.80 * n_v))
        idx_tr = np.arange(0, n_tr)
        idx_sel = np.arange(n_tr, n_sel)
        idx_cal = np.arange(n_sel, n_v)

    mu = va_cl_raw[idx_tr][va_cl_cm[idx_tr]].mean(axis=0).astype(np.float32)
    sd = (va_cl_raw[idx_tr][va_cl_cm[idx_tr]].std(axis=0) + 1e-6).astype(np.float32)

    X_v_cl = augment_bag_features(va_cl_raw, mu, sd, cand_mask=va_cl_cm)
    X_v_op = augment_bag_features(va_op_raw, mu, sd, cand_mask=va_op_cm)
    X_te = augment_bag_features(te_raw, mu, sd, cand_mask=te_cm)
    X_te_os = augment_bag_features(te_os_raw, mu, sd, cand_mask=te_os_cm)
    f_raw, f_in = va_cl_raw.shape[-1], X_v_cl.shape[-1]

    # Build frozen dev-set calibration split (50% present, 50% withheld)
    cal_n = len(idx_cal)
    cal_half = cal_n // 2
    cal_cl_idx, cal_op_idx = idx_cal[:cal_half], idx_cal[cal_half:]
    X_cal = np.concatenate([X_v_cl[cal_cl_idx], X_v_op[cal_op_idx]], axis=0)
    P_cal = np.concatenate([va_cl_pk[cal_cl_idx], va_op_pk[cal_op_idx]], axis=0)
    M_cal = np.concatenate([va_cl_cm[cal_cl_idx], va_op_cm[cal_op_idx]], axis=0)
    y_cal = np.concatenate([np.zeros(len(cal_cl_idx), dtype=np.int32), np.ones(len(cal_op_idx), dtype=np.int32)])

    results: dict[str, Any] = {}
    pw_max = np.where(te_os_cm, X_te_os[:, :, :f_raw].mean(axis=-1), -1e9).max(axis=1)
    pw_p = np.where(te_os_cm.any(1), 1.0 / (1.0 + np.exp(np.clip(pw_max, -20.0, 20.0))), 1.0)
    pw_cal_max = np.where(M_cal, X_cal[:, :, :f_raw].mean(axis=-1), -1e9).max(axis=1)
    pw_cal_p = np.where(M_cal.any(1), 1.0 / (1.0 + np.exp(np.clip(pw_cal_max, -20.0, 20.0))), 1.0)
    pw_em, _, _ = prospective_platt_em_sweep(pw_cal_p, y_cal, pw_p, te_is_wh)
    results["pointwise_z_avg"] = {**compute_openset_summary(te_is_wh, pw_p), "prospective_saerens_em": pw_em}

    clf = make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", probability=True, random_state=seed))
    clf.fit(
        np.concatenate([score_margin_features(X_v_cl[idx_tr], f_raw, va_cl_cm[idx_tr]), score_margin_features(X_v_op[idx_tr], f_raw, va_op_cm[idx_tr])], 0),
        np.concatenate([np.zeros(len(idx_tr), np.int32), np.ones(len(idx_tr), np.int32)]),
    )
    svm_p = clf.predict_proba(score_margin_features(X_te_os, f_raw, te_os_cm))[:, 1]
    svm_cal_p = clf.predict_proba(score_margin_features(X_cal, f_raw, M_cal))[:, 1]
    svm_em, _, _ = prospective_platt_em_sweep(svm_cal_p, y_cal, svm_p, te_is_wh)
    results["score_margin_svm"] = {
        "n_support_vectors": int(clf.named_steps["svc"].support_vectors_.shape[0]),
        **compute_openset_summary(te_is_wh, svm_p),
        "prospective_saerens_em": svm_em,
    }

    models = {
        "pointwise_mlp": PointwiseMLP(f_in, d=128),
        "set_1d_transformer": Set1DTransformer(f_in, d=128, n_layers=3),
        "specset_2d_obs_only": SpecSetScratch(f_in, use_falsif=False),
        "specset_2d_full_unobs": SpecSetScratch(f_in, use_falsif=True),
    }
    for name, net in models.items():
        trained = train_arbitrator(
            net,
            X_v_cl[idx_tr], va_cl_pk[idx_tr], va_cl_cm[idx_tr], va_cl_y[idx_tr],
            X_v_op[idx_tr], va_op_pk[idx_tr], va_op_cm[idx_tr],
            X_v_cl[idx_sel], va_cl_pk[idx_sel], va_cl_cm[idx_sel], va_cl_y[idx_sel],
            X_v_op[idx_sel], va_op_pk[idx_sel], va_op_cm[idx_sel],
            steps=steps, batch_size=batch_size, seed=seed,
        )
        lg_os = predict_logits_eval(trained, X_te_os, te_os_pk, te_os_cm, device=device, use_bf16=(device.type == "cuda"))
        lg_cl = predict_logits_eval(trained, X_te, te_pk, te_cm, device=device, use_bf16=(device.type == "cuda"))
        lg_cal = predict_logits_eval(trained, X_cal, P_cal, M_cal, device=device, use_bf16=(device.type == "cuda"))
        probs = np.exp(lg_os - lg_os.max(1, keepdims=True)); probs /= probs.sum(1, keepdims=True)
        p_nov = probs[:, K_BAG]
        p_cal = np.exp(lg_cal - lg_cal.max(1, keepdims=True)); p_cal = (p_cal / p_cal.sum(1, keepdims=True))[:, K_BAG]
        em_sw, _, _ = prospective_platt_em_sweep(p_cal, y_cal, p_nov, te_is_wh)
        closed_h1 = float(((te_y < K_BAG) & (lg_cl[:, :K_BAG].argmax(1) == te_y)).mean())
        results[name] = {
            "n_params": sum(p.numel() for p in trained.parameters()),
            "closed_hit@1": round(closed_h1, 4),
            **compute_openset_summary(te_is_wh, p_nov),
            "prospective_saerens_em": em_sw,
        }
        if name == "specset_2d_full_unobs":
            torch.save({"state_dict": trained.state_dict(), "mu": mu, "sd": sd}, out_dir / "specset_best.pt")

    (out_dir / "specset_ablation.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


def run_smoke_test(seed: int = 42) -> dict[str, Any]:
    """Clean-checkout smoke test: H-shift verification, complete/short/empty bags, determinism, and permutation equivariance."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # 1. Rebuild peak matrix on a synthetic example verifying independent +/-1 H neighbor matching
    obs = (np.array([15000, 20000, 25000], dtype=np.int64), np.array([0.5, 1.0, 0.3], dtype=np.float32))
    pred0 = (np.array([15000, 19898, 28500], dtype=np.int64), np.array([np.sqrt(0.3), np.sqrt(0.4), np.sqrt(0.3)], dtype=np.float32))
    pred1 = (np.array([15000, 20000, 25000], dtype=np.int64), np.array([np.sqrt(0.3), np.sqrt(0.5), np.sqrt(0.2)], dtype=np.float32))
    c_preds: list[Any] = [pred0, pred1] + [None] * (K_BAG - 2)
    vm_syn = np.array([True, True] + [False] * (K_BAG - 2), dtype=bool)
    pk_syn = build_peak_cand_matrix(obs, c_preds, valid_mask=vm_syn)
    # Peak 0 (highest intensity: 20000) has isolated -1 H match at 19898 (prob 0.4) -> 0.5*0.4*10 = 2.0
    assert abs(float(pk_syn[0, 0, 3]) - 2.0) < 1e-5, f"H-shift verification failed: {pk_syn[0, 0, 3]}"
    assert np.all(pk_syn[2:] == 0.0), "Padded slots in peak matrix must be identically zero"

    # 2. Score complete (16), short (5), and empty (0) candidate bags
    raw = rng.normal(size=(3, K_BAG, 4)).astype(np.float32)
    cm = np.zeros((3, K_BAG), dtype=bool)
    cm[0, :16] = True
    cm[1, :5] = True
    mu, sd = np.zeros(4, dtype=np.float32), np.ones(4, dtype=np.float32)
    X = augment_bag_features(raw, mu, sd, cand_mask=cm)
    pk = rng.uniform(0.0, 1.0, size=(3, K_BAG, N_TOT_PK, PK_FEAT_DIM)).astype(np.float32)
    pk[~cm] = 0.0

    net = SpecSetScratch(f_dim=16, use_falsif=True)
    net.train()  # intentionally leave in train mode to verify predict_logits_eval enforces eval() & restores!
    lg1 = predict_logits_eval(net, X, pk, cm, device="cpu", use_bf16=False)
    lg2 = predict_logits_eval(net, X, pk, cm, device="cpu", use_bf16=False)
    assert net.training, "Training mode was not restored after predict_logits_eval"
    np.testing.assert_allclose(lg1, lg2, rtol=0.0, atol=0.0)
    assert np.all(np.isfinite(lg1))

    # Empty bag must assign probability 1.0 to NONE_OF_ABOVE
    ex2 = np.exp(lg1[2] - lg1[2].max())
    p_none_empty = float(ex2[K_BAG] / ex2.sum())
    assert abs(p_none_empty - 1.0) < 1e-6

    # 3. Evaluation-time permutation equivariance on complete & short bags
    perm = rng.permutation(K_BAG)
    inv_perm = np.argsort(perm)
    Xp = augment_bag_features(raw[:, perm, :], mu, sd, cand_mask=cm[:, perm])
    lgp = predict_logits_eval(net, Xp, pk[:, perm, :, :], cm[:, perm], device="cpu", use_bf16=False)
    max_cand_diff = max(
        float(np.max(np.abs(lg1[bi, :K_BAG][cm[bi]] - lgp[bi, :K_BAG][inv_perm][cm[bi]]))) for bi in (0, 1)
    )
    max_none_diff = max(abs(float(lg1[bi, K_BAG] - lgp[bi, K_BAG])) for bi in (0, 1))
    assert max_cand_diff < 1e-4 and max_none_diff < 1e-4

    summary = {
        "smoke_test_passed": True,
        "hshift_isolated_minus1h_ch3": round(float(pk_syn[0, 0, 3]), 5),
        "complete_16_finite": True,
        "short_5_finite": True,
        "empty_0_p_none": round(p_none_empty, 6),
        "repeatability_max_abs_diff": float(np.max(np.abs(lg1 - lg2))),
        "permutation_equivariance_max_cand_diff": round(max_cand_diff, 7),
        "permutation_invariance_max_none_diff": round(max_none_diff, 7),
    }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Train and evaluate SpecSet 2D open-set arbitration + prospective Saerens EM.")
    ap.add_argument("--bags-npz", type=Path, default=Path("data/specset_bags.npz"))
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/specset"))
    ap.add_argument("--steps", type=int, default=1800)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke-test", action="store_true", help="Run clean-checkout CPU smoke test (H-shift, complete/short/empty lists, determinism, permutation equivariance).")
    args = ap.parse_args()
    if args.smoke_test:
        print(json.dumps(run_smoke_test(args.seed), indent=2))
        return
    res = run_ablation(args.bags_npz, args.out_dir, args.steps, args.batch_size, args.seed)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

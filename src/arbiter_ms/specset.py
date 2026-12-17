"""SpecSetScratch (747,253 params): 2D Axial Peak x Candidate Open-Set Arbitrator & Prospective Saerens EM."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn

N_OBS_PK = 44
N_UNOBS_PK = 24
N_TOT_PK = N_OBS_PK + N_UNOBS_PK
PK_FEAT_DIM = 8


def _nearest_shift_prob(pb: np.ndarray, pv_prob: np.ndarray, target: np.ndarray, tol: int = 3) -> np.ndarray:
    """Lookup nearest predicted peak probability within +/-tol bins, checking both searchsorted neighbors."""
    if len(pb) == 0 or len(target) == 0:
        return np.zeros(len(target), dtype=np.float32)
    ir = np.searchsorted(pb, target)
    il = np.clip(ir - 1, 0, len(pb) - 1)
    ir = np.clip(ir, 0, len(pb) - 1)
    dl = np.abs(target - pb[il])
    dr = np.abs(target - pb[ir])
    bi = np.where(dl <= dr, il, ir)
    bd = np.minimum(dl, dr)
    return np.where(bd <= tol, pv_prob[bi], 0.0).astype(np.float32)


def build_ce_aligned_pred_spectrum(
    ce5_preds: list[tuple[np.ndarray, np.ndarray] | None] | None,
    obs: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Blend 5-CE predicted spectra via candidate-specific softmax alignment weights (temperature x8)."""
    if not ce5_preds:
        return None
    qb, qv = obs[0], obs[1]
    if len(qb) == 0:
        return ce5_preds[2] if len(ce5_preds) >= 3 else ce5_preds[0]

    scores = np.zeros(len(ce5_preds), dtype=np.float64)
    q_norm = float(np.linalg.norm(qv)) + 1e-8
    for ei, pr in enumerate(ce5_preds):
        if pr is None or len(pr[0]) == 0:
            scores[ei] = -1.0
            continue
        pb, pv = pr[0], pr[1].astype(np.float64)
        idx_r = np.searchsorted(pb, qb)
        idx_l = np.clip(idx_r - 1, 0, len(pb) - 1)
        idx_r = np.clip(idx_r, 0, len(pb) - 1)
        dl = np.abs(qb - pb[idx_l])
        dr = np.abs(qb - pb[idx_r])
        bi = np.where(dl <= dr, idx_l, idx_r)
        bd = np.minimum(dl, dr)
        hit = np.where(bd <= 2, pv[bi], 0.0)
        scores[ei] = float(np.dot(qv, hit) / (q_norm * (float(np.linalg.norm(pv)) + 1e-8)))

    w = np.exp(np.clip((scores - scores.max()) * 8.0, -20.0, 0.0))
    w /= w.sum() + 1e-12

    merged: dict[int, float] = {}
    for we, pr in zip(w, ce5_preds):
        if we < 1e-3 or pr is None or len(pr[0]) == 0:
            continue
        pb, pv = pr[0], pr[1].astype(np.float64)
        p_prob = pv * pv
        s_p = float(p_prob.sum())
        if s_p <= 1e-12:
            continue
        p_prob = (p_prob / s_p) * float(we)
        for b, v in zip(pb, p_prob):
            bi = int(b)
            merged[bi] = merged.get(bi, 0.0) + float(v)
    if not merged:
        return None
    items = sorted(merged.items())
    return (
        np.array([k for k, _ in items], dtype=np.int64),
        np.sqrt(np.array([v for _, v in items], dtype=np.float32)),
    )


def build_peak_cand_matrix(
    obs: tuple[np.ndarray, np.ndarray],
    cand_preds: list[tuple[np.ndarray, np.ndarray] | None],
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Build (K, 68, 8) tensor: up to 44 observed peak slots + up to 24 predicted-but-unobserved peak slots.

    Fixes H-shift matching by checking both searchsorted neighbors and gating -1 H and +1 H shifts independently.
    Computes channel-7 bag-relative contrast strictly over valid candidates and keeps padded slots identically zero.
    """
    K = len(cand_preds)
    mat = np.zeros((K, N_TOT_PK, PK_FEAT_DIM), dtype=np.float32)
    if valid_mask is None:
        vm = np.array([pr is not None for pr in cand_preds], dtype=bool)
    else:
        vm = np.asarray(valid_mask, dtype=bool)
    qb, qv = obs[0], obs[1]
    if len(qb) == 0 or not vm.any():
        return mat

    if len(qb) > N_OBS_PK:
        ti = np.argpartition(qv, -N_OBS_PK)[-N_OBS_PK:]
        o_b, o_v = qb[ti], qv[ti]
    else:
        o_b, o_v = qb, qv
    ord_o = np.argsort(-o_v)
    o_b, o_v = o_b[ord_o], o_v[ord_o]
    n_o = len(o_b)
    o_norm = o_v / max(float(o_v.max()), 1e-6)

    unobs_pool: dict[int, float] = {}
    cand_maps: list[tuple[np.ndarray, np.ndarray]] = []
    for k, pr in enumerate(cand_preds):
        if (not vm[k]) or pr is None or len(pr[0]) == 0:
            cand_maps.append((np.zeros(0, np.int64), np.zeros(0, np.float32)))
            continue
        pb, pv = pr[0], pr[1].astype(np.float32)
        pv_prob = pv * pv
        pv_prob /= max(float(pv_prob.sum()), 1e-8)
        cand_maps.append((pb, pv_prob))

        if n_o > 0 and len(pb) > 0:
            idx_r = np.searchsorted(pb, o_b)
            idx_l = np.clip(idx_r - 1, 0, len(pb) - 1)
            idx_r = np.clip(idx_r, 0, len(pb) - 1)
            dl, dr = np.abs(o_b - pb[idx_l]), np.abs(o_b - pb[idx_r])
            best_i = np.where(dl <= dr, idx_l, idx_r)
            best_d = np.minimum(dl, dr)
            exact_hit = np.exp(-0.5 * (best_d / 1.5) ** 2) * pv_prob[best_i]
            # Independent +/-1 H (101 x 0.01 Da bins) shift lookups checking both neighbors
            h1_minus = _nearest_shift_prob(pb, pv_prob, o_b - 101, tol=3)
            h1_plus = _nearest_shift_prob(pb, pv_prob, o_b + 101, tol=3)
            h1_hit = 0.5 * (h1_minus + h1_plus)
            mat[k, :n_o, 0] = exact_hit * 10.0
            mat[k, :n_o, 1] = np.log1p(exact_hit * 100.0)
            mat[k, :n_o, 2] = (best_d <= 2).astype(np.float32)
            mat[k, :n_o, 3] = h1_hit * 10.0
            mat[k, :n_o, 4] = o_norm
            mat[k, :n_o, 5] = o_b / 100000.0
            mat[k, :n_o, 6] = 1.0

        if len(pb) > 0:
            for pi in np.argsort(-pv_prob)[: min(20, len(pb))]:
                if pv_prob[pi] < 0.01:
                    break
                b_val = int(pb[pi])
                ir = int(np.searchsorted(qb, b_val))
                d_obs = 999999
                if ir < len(qb):
                    d_obs = min(d_obs, abs(int(qb[ir]) - b_val))
                if ir > 0:
                    d_obs = min(d_obs, abs(int(qb[ir - 1]) - b_val))
                if d_obs > 3:
                    key_b = (b_val // 3) * 3 + 1
                    unobs_pool[key_b] = max(unobs_pool.get(key_b, 0.0), float(pv_prob[pi]))

    if unobs_pool:
        u_bins = np.array([kv[0] for kv in sorted(unobs_pool.items(), key=lambda kv: -kv[1])[:N_UNOBS_PK]], dtype=np.int64)
        n_u = len(u_bins)
        for k, (pb, pv_prob) in enumerate(cand_maps):
            if (not vm[k]) or len(pb) == 0:
                continue
            idx_r = np.searchsorted(pb, u_bins)
            idx_l = np.clip(idx_r - 1, 0, len(pb) - 1)
            idx_r = np.clip(idx_r, 0, len(pb) - 1)
            dl, dr = np.abs(u_bins - pb[idx_l]), np.abs(u_bins - pb[idx_r])
            best_i = np.where(dl <= dr, idx_l, idx_r)
            best_d = np.minimum(dl, dr)
            fal_prob = np.where(best_d <= 3, pv_prob[best_i], 0.0)
            s_off = N_OBS_PK
            mat[k, s_off : s_off + n_u, 0] = fal_prob * 10.0
            mat[k, s_off : s_off + n_u, 1] = np.log1p(fal_prob * 100.0)
            mat[k, s_off : s_off + n_u, 2] = (fal_prob > 0.015).astype(np.float32)
            mat[k, s_off : s_off + n_u, 5] = u_bins / 100000.0
            mat[k, s_off : s_off + n_u, 6] = -1.0

    # Bag-relative contrast strictly over valid candidates
    mu0 = mat[vm, :, 0].mean(axis=0, keepdims=True)
    mat[vm, :, 7] = mat[vm, :, 0] - mu0
    mat[~vm] = 0.0
    return mat


def augment_bag_features(
    raw: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
    cand_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Standardize raw channel scores and append within-bag z-score, gap-to-max, and rank percentile.

    Computes all within-bag statistics strictly over valid candidate slots (`cand_mask == True`) and
    zeroes padded slots cleanly so short or empty lists never leak padding artifacts.
    """
    N, K, F = raw.shape
    if cand_mask is None:
        cm = np.ones((N, K), dtype=bool)
    else:
        cm = np.asarray(cand_mask, dtype=bool)
    g = np.clip((raw - mu[None, None, :]) / (sd[None, None, :] + 1e-6), -6.0, 6.0).astype(np.float32)
    out = np.zeros((N, K, 4 * F), dtype=np.float32)
    for i in range(N):
        vi = np.flatnonzero(cm[i])
        nv = len(vi)
        if nv == 0:
            continue
        gv = g[i, vi]  # (nv, F)
        out[i, vi, 0:F] = gv
        if nv == 1:
            out[i, vi, F : 2 * F] = 0.0
            out[i, vi, 2 * F : 3 * F] = 0.0
            out[i, vi, 3 * F : 4 * F] = 0.0
        else:
            gv64 = gv.astype(np.float64)
            bmu = gv64.mean(axis=0, keepdims=True)
            bsd = gv64.std(axis=0, keepdims=True) + 1e-5
            bz = np.clip((gv64 - bmu) / bsd, -5.0, 5.0).astype(np.float32)
            bmax = gv.max(axis=0, keepdims=True)
            bgap = bmax - gv
            rk = np.zeros_like(gv)
            for fi in range(F):
                # Tie-safe average rank for exact permutation equivariance
                vals = gv[:, fi]
                # Higher score -> smaller rank (0 = best, 1 = worst)
                order = np.argsort(-vals, kind="mergesort")
                sorted_v = vals[order]
                r_arr = np.empty(nv, dtype=np.float32)
                j = 0
                while j < nv:
                    k_end = j + 1
                    while k_end < nv and sorted_v[k_end] == sorted_v[j]:
                        k_end += 1
                    avg_r = 0.5 * (j + k_end - 1) / float(nv - 1)
                    r_arr[order[j:k_end]] = avg_r
                    j = k_end
                rk[:, fi] = r_arr
            out[i, vi, F : 2 * F] = bz
            out[i, vi, 2 * F : 3 * F] = bgap
            out[i, vi, 3 * F : 4 * F] = rk
    return out


def _masked_top2_and_best(c_feat: torch.Tensor, cm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (c_max, c_gap, best_c_idx, has_any_valid) strictly over valid slots `cm` (B, K)."""
    B, K, F = c_feat.shape
    n_valid = cm.sum(dim=1)  # (B,)
    has_any = n_valid > 0
    has_two = n_valid >= 2
    neg_inf = torch.tensor(-1e4, dtype=c_feat.dtype, device=c_feat.device)
    masked_c = torch.where(cm.unsqueeze(-1), c_feat, neg_inf)
    if K >= 2:
        top2 = torch.topk(masked_c, k=2, dim=1).values  # (B, 2, F)
        c_max = torch.where(has_any[:, None], top2[:, 0], torch.zeros((B, F), dtype=c_feat.dtype, device=c_feat.device))
        c_gap = torch.where(has_two[:, None], top2[:, 0] - top2[:, 1], torch.zeros((B, F), dtype=c_feat.dtype, device=c_feat.device))
    else:
        c_max = torch.where(has_any[:, None], masked_c[:, 0], torch.zeros((B, F), dtype=c_feat.dtype, device=c_feat.device))
        c_gap = torch.zeros((B, F), dtype=c_feat.dtype, device=c_feat.device)
    mean_c = c_feat.mean(dim=-1).masked_fill(~cm, -1e9)
    best_c = mean_c.argmax(dim=1)  # (B,) — index 0 if empty, masked out downstream via has_any
    return c_max, c_gap, best_c, has_any


class PointwiseMLP(nn.Module):
    def __init__(self, f_dim: int, d: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(f_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(0.20),
            nn.Linear(d, d), nn.GELU(), nn.Dropout(0.20), nn.Linear(d, 1),
        )

    def forward(
        self,
        c_feat: torch.Tensor,
        pk_mat: torch.Tensor | None = None,
        cand_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, K, _ = c_feat.shape
        cm = torch.ones((B, K), dtype=torch.bool, device=c_feat.device) if cand_mask is None else cand_mask.bool()
        cm_f = cm.to(c_feat.dtype)
        logits = self.net(c_feat * cm_f.unsqueeze(-1)).squeeze(-1).float()
        has_any = cm.any(dim=1)
        masked_l = logits.masked_fill(~cm, -1e9)
        max_l = masked_l.amax(dim=-1, keepdim=True)
        none_l = torch.where(has_any[:, None], -max_l, torch.full_like(max_l, 10.0))
        return torch.cat([masked_l, none_l], dim=-1)


class Set1DTransformer(nn.Module):
    def __init__(self, f_dim: int, d: int = 128, n_layers: int = 3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(f_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(0.20))
        self.none_tok = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.none_proj = nn.Linear(2 * f_dim, d)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(d_model=d, nhead=4, dim_feedforward=2 * d, dropout=0.20, activation="gelu", batch_first=True)
            for _ in range(n_layers)
        )
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.20), nn.Linear(d, 1))
        self.base_skip = nn.Linear(f_dim, 1)
        self.none_skip = nn.Linear(2 * f_dim, 1)

    def forward(
        self,
        c_feat: torch.Tensor,
        pk_mat: torch.Tensor | None = None,
        cand_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, K, _ = c_feat.shape
        cm = torch.ones((B, K), dtype=torch.bool, device=c_feat.device) if cand_mask is None else cand_mask.bool()
        cm_f = cm.to(c_feat.dtype)
        cf = c_feat * cm_f.unsqueeze(-1)
        h_c = self.inp(cf) * cm_f.unsqueeze(-1)
        c_max, c_gap, _, _ = _masked_top2_and_best(cf, cm)
        n_raw = torch.cat([c_max, c_gap], dim=-1)
        h = torch.cat([h_c, self.none_tok.expand(B, 1, -1) + self.none_proj(n_raw).unsqueeze(1)], dim=1)
        seq_pad = torch.cat([~cm, torch.zeros((B, 1), dtype=torch.bool, device=c_feat.device)], dim=1)
        for lyr in self.layers:
            h = lyr(h, src_key_padding_mask=seq_pad)
        out = (self.head(h).squeeze(-1) + torch.cat([self.base_skip(cf).squeeze(-1), self.none_skip(n_raw)], dim=-1)).float()
        cand_out = out[:, :K].masked_fill(~cm, -1e9)
        return torch.cat([cand_out, out[:, K:]], dim=-1)


class SpecSetScratch(nn.Module):
    """747K-parameter (747,253) 2D Axial Peak x Candidate Set Transformer with candidate validity masking and NONE sink."""

    def __init__(self, f_dim: int, pk_dim: int = PK_FEAT_DIM, d_pk: int = 64, d_c: int = 128, n_axial: int = 3, use_falsif: bool = True):
        super().__init__()
        self.use_falsif = use_falsif
        self.pk_inp = nn.Sequential(nn.Linear(pk_dim, d_pk), nn.LayerNorm(d_pk), nn.GELU(), nn.Dropout(0.20))
        self.pk_axis = nn.ModuleList(
            nn.TransformerEncoderLayer(d_model=d_pk, nhead=4, dim_feedforward=2 * d_pk, dropout=0.20, activation="gelu", batch_first=True)
            for _ in range(n_axial)
        )
        self.cand_axis = nn.ModuleList(
            nn.TransformerEncoderLayer(d_model=d_pk, nhead=4, dim_feedforward=2 * d_pk, dropout=0.20, activation="gelu", batch_first=True)
            for _ in range(n_axial)
        )
        self.pk_pool_obs = nn.Linear(d_pk, 1)
        self.pk_pool_fal = nn.Linear(d_pk, 1)
        self.cand_proj = nn.Sequential(nn.Linear(f_dim + 2 * d_pk + 4, d_c), nn.LayerNorm(d_c), nn.GELU(), nn.Dropout(0.20))
        self.none_tok = nn.Parameter(torch.randn(1, 1, d_c) * 0.02)
        self.none_proj = nn.Sequential(nn.Linear(2 * f_dim + 2 * d_pk + 4, d_c), nn.LayerNorm(d_c), nn.GELU(), nn.Dropout(0.20))
        self.set_layers = nn.ModuleList(
            nn.TransformerEncoderLayer(d_model=d_c, nhead=4, dim_feedforward=3 * d_c, dropout=0.20, activation="gelu", batch_first=True)
            for _ in range(3)
        )
        self.out_head = nn.Sequential(nn.LayerNorm(d_c), nn.Dropout(0.20), nn.Linear(d_c, d_c // 2), nn.GELU(), nn.Linear(d_c // 2, 1))
        self.base_skip = nn.Linear(f_dim, 1)
        self.none_skip = nn.Linear(2 * f_dim, 1)

    def forward(
        self,
        c_feat: torch.Tensor,
        pk_mat: torch.Tensor,
        cand_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, K, P, _ = pk_mat.shape
        cm = torch.ones((B, K), dtype=torch.bool, device=c_feat.device) if cand_mask is None else cand_mask.bool()
        cm_f = cm.to(c_feat.dtype)
        cf = c_feat * cm_f.unsqueeze(-1)
        pm = pk_mat.clone() * cm_f[:, :, None, None]
        if not self.use_falsif:
            pm[:, :, N_OBS_PK:, :] = 0.0

        # Candidate-axis padding mask: unmask slot 0 inside empty bags to avoid softmax(-inf)=NaN, then zero out
        cb_pad = (~cm).clone()
        empty_rows = ~cm.any(dim=1)
        if empty_rows.any():
            cb_pad[empty_rows, 0] = False
        cb_pad_bp = cb_pad.unsqueeze(1).expand(B, P, K).reshape(B * P, K)

        h = self.pk_inp(pm) * cm_f[:, :, None, None]
        for pb, cb in zip(self.pk_axis, self.cand_axis):
            h = pb(h.reshape(B * K, P, -1)).view(B, K, P, -1) * cm_f[:, :, None, None]
            h = (
                cb(h.permute(0, 2, 1, 3).reshape(B * P, K, -1), src_key_padding_mask=cb_pad_bp)
                .view(B, P, K, -1)
                .permute(0, 2, 1, 3)
            ) * cm_f[:, :, None, None]

        h_obs = h[:, :, :N_OBS_PK]
        p_obs = (h_obs * torch.softmax(self.pk_pool_obs(h_obs).squeeze(-1), dim=-1).unsqueeze(-1)).sum(dim=2) * cm_f.unsqueeze(-1)
        h_fal = h[:, :, N_OBS_PK:]
        p_fal = (h_fal * torch.softmax(self.pk_pool_fal(h_fal).squeeze(-1), dim=-1).unsqueeze(-1)).sum(dim=2) * cm_f.unsqueeze(-1)
        if not self.use_falsif:
            p_fal = p_fal * 0.0

        p_stat = torch.cat(
            [
                pm[:, :, :N_OBS_PK, 2].mean(dim=-1, keepdim=True),
                (pm[:, :, :N_OBS_PK, 0] * pm[:, :, :N_OBS_PK, 4]).mean(dim=-1, keepdim=True),
                pm[:, :, N_OBS_PK:, 0].sum(dim=-1, keepdim=True),
                pm[:, :, N_OBS_PK:, 2].sum(dim=-1, keepdim=True),
            ],
            dim=-1,
        ) * cm_f.unsqueeze(-1)
        h_c = self.cand_proj(torch.cat([cf, p_obs, p_fal, p_stat], dim=-1)) * cm_f.unsqueeze(-1)

        c_max, c_gap, best_c, has_any = _masked_top2_and_best(cf, cm)
        n_raw = torch.cat([c_max, c_gap], dim=-1)
        ar_b = torch.arange(B, device=c_feat.device)
        ha_f = has_any.to(c_feat.dtype).unsqueeze(-1)
        n_in = torch.cat(
            [c_max, c_gap, p_obs[ar_b, best_c] * ha_f, p_fal[ar_b, best_c] * ha_f, p_stat[ar_b, best_c] * ha_f],
            dim=-1,
        )
        h_none = self.none_tok.expand(B, 1, -1) + self.none_proj(n_in).unsqueeze(1)

        seq = torch.cat([h_c, h_none], dim=1)
        seq_pad = torch.cat([~cm, torch.zeros((B, 1), dtype=torch.bool, device=c_feat.device)], dim=1)
        for lyr in self.set_layers:
            seq = lyr(seq, src_key_padding_mask=seq_pad)

        out = (self.out_head(seq).squeeze(-1) + torch.cat([self.base_skip(cf).squeeze(-1), self.none_skip(n_raw)], dim=-1)).float()
        cand_out = out[:, :K].masked_fill(~cm, -1e9)
        return torch.cat([cand_out, out[:, K:]], dim=-1)


def predict_logits_eval(
    net: nn.Module,
    c_feat: np.ndarray,
    pk_mat: np.ndarray | None = None,
    cand_mask: np.ndarray | None = None,
    batch_size: int = 256,
    device: str | torch.device = "cuda",
    use_bf16: bool = True,
) -> np.ndarray:
    """Deterministic evaluation-mode forward pass that preserves and restores `net.training`."""
    was_training = net.training
    dev = torch.device(device)
    net.eval()
    assert all(not m.training for m in net.modules()), "Model module remained in training mode!"
    outs = []
    try:
        with torch.inference_mode():
            for i in range(0, len(c_feat), batch_size):
                xb = torch.from_numpy(c_feat[i : i + batch_size]).to(dev, non_blocking=True)
                pb = torch.from_numpy(pk_mat[i : i + batch_size]).to(dev, non_blocking=True) if pk_mat is not None else None
                mb = torch.from_numpy(cand_mask[i : i + batch_size]).to(dev, non_blocking=True) if cand_mask is not None else None
                if use_bf16 and dev.type == "cuda":
                    with torch.autocast("cuda", torch.bfloat16):
                        lg = net(xb, pb, mb)
                else:
                    lg = net(xb, pb, mb)
                outs.append(lg.float().cpu().numpy())
    finally:
        net.train(was_training)
    return np.concatenate(outs, axis=0)


def saerens_em_adapt(p_cal: np.ndarray, pi_train: float, max_iter: int = 80, tol: float = 1e-6) -> tuple[float, np.ndarray]:
    """Unsupervised Saerens-Latinne-Decaestecker (2002) EM test-time prior adaptation."""
    pi_hat = float(pi_train)
    post = p_cal.copy()
    for _ in range(max_iter):
        num = p_cal * (pi_hat / pi_train)
        den = num + (1.0 - p_cal) * ((1.0 - pi_hat) / (1.0 - pi_train))
        post = num / np.maximum(den, 1e-12)
        new_pi = float(np.clip(post.mean(), 1e-3, 1.0 - 1e-3))
        if abs(new_pi - pi_hat) < tol:
            pi_hat = new_pi
            break
        pi_hat = new_pi
    return pi_hat, post


def apply_platt_calibrator(p_raw: np.ndarray | float, platt: dict[str, Any]) -> np.ndarray | float:
    """Apply a frozen 1D Platt calibrator dict (`coef`, `intercept`, `prior_log_odds`, `eps`) to raw NONE probabilities."""
    eps = float(platt.get("eps", 1e-5))
    is_scalar = np.ndim(p_raw) == 0
    arr = np.asarray(p_raw, dtype=np.float64)
    pc = np.clip(arr, eps, 1.0 - eps)
    z = np.log(pc / (1.0 - pc))
    logit = float(platt["coef"]) * z + float(platt["intercept"]) + float(platt["prior_log_odds"])
    out = np.clip(1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0))), eps, 1.0 - eps)
    return float(out) if is_scalar else out


def apply_saerens_em(
    p_cal: np.ndarray | list[float],
    pi_train: float,
    max_iter: int = 80,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Cohort-level unsupervised Saerens-Latinne-Decaestecker (2002) EM prior shift adaptation."""
    arr = np.asarray(p_cal, dtype=np.float64)
    pi_hat, post = saerens_em_adapt(arr, float(pi_train), max_iter=max_iter, tol=tol)
    return {
        "estimated_prior": round(float(pi_hat), 6),
        "source_prior": round(float(pi_train), 6),
        "adapted_p_absent": [round(float(x), 6) for x in post],
    }


def _binary_logloss(p: np.ndarray, y: np.ndarray, eps: float = 1e-6) -> float:
    pc = np.clip(p, eps, 1.0 - eps)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def prospective_platt_em_sweep(
    cal_p: np.ndarray,
    cal_y: np.ndarray,
    te_p: np.ndarray,
    te_y: np.ndarray,
    priors: tuple[float, ...] = (0.05, 0.15, 0.25, 0.35, 0.45, 0.55),
    n_rep: int = 30,
    cohort_size: int = 2000,
    seed: int = 2026,
) -> tuple[dict[str, Any], np.ndarray, Any]:
    """Fit 1D Platt strictly on a frozen structure-disjoint dev partition, then run unlabeled Saerens EM on test.

    Reports true per-cohort MAE across all (prior x replicate) cohorts, pooled RMSE, mean signed bias,
    mean absolute bias across priors, and unadapted vs. post-EM vs. prevalence-only Brier/log-loss references.
    """
    from sklearn.linear_model import LogisticRegression

    eps = 1e-5
    cal_y_i = np.asarray(cal_y, dtype=np.int32)
    te_y_i = np.asarray(te_y, dtype=np.int32)
    z_cal = np.log(np.clip(cal_p, eps, 1.0 - eps) / (1.0 - np.clip(cal_p, eps, 1.0 - eps))).reshape(-1, 1)
    z_te = np.log(np.clip(te_p, eps, 1.0 - eps) / (1.0 - np.clip(te_p, eps, 1.0 - eps))).reshape(-1, 1)

    pi_cal = float(np.clip(cal_y_i.mean(), 0.02, 0.98))
    prior_lo = float(math.log(pi_cal / (1.0 - pi_cal)))
    pl = LogisticRegression(C=10.0, class_weight="balanced", max_iter=1000)
    pl.fit(z_cal, cal_y_i)
    p_cal_te = 1.0 / (1.0 + np.exp(-np.clip(pl.decision_function(z_te) + prior_lo, -20.0, 20.0)))
    p_cal_te = np.clip(p_cal_te, eps, 1.0 - eps)

    pos_idx, neg_idx = np.flatnonzero(te_y_i == 1), np.flatnonzero(te_y_i == 0)
    rng = np.random.default_rng(seed)
    sweep: dict[str, Any] = {}
    all_errs: list[float] = []
    mean_abs_biases: list[float] = []
    for pi_true in priors:
        ests, br_platt, br_em, br_prev_em, ll_platt, ll_em = [], [], [], [], [], []
        n_pos = max(1, int(round(cohort_size * pi_true)))
        n_neg = cohort_size - n_pos
        for _ in range(n_rep):
            sel = np.concatenate([rng.choice(pos_idx, n_pos, replace=True), rng.choice(neg_idx, n_neg, replace=True)])
            y_s = np.concatenate([np.ones(n_pos, dtype=np.float64), np.zeros(n_neg, dtype=np.float64)])
            p_s = p_cal_te[sel]
            pi_hat, post = saerens_em_adapt(p_s, pi_cal)
            ests.append(pi_hat)
            all_errs.append(pi_hat - float(pi_true))
            br_platt.append(float(np.mean((p_s - y_s) ** 2)))
            br_em.append(float(np.mean((post - y_s) ** 2)))
            br_prev_em.append(float(np.mean((pi_hat - y_s) ** 2)))
            ll_platt.append(_binary_logloss(p_s, y_s))
            ll_em.append(_binary_logloss(post, y_s))
        ests_arr = np.asarray(ests, dtype=np.float64)
        est_m = float(ests_arr.mean())
        mean_abs_biases.append(abs(est_m - float(pi_true)))
        prev_oracle_brier = float(pi_true * (1.0 - pi_true))
        prev_oracle_ll = float(-(pi_true * math.log(pi_true) + (1.0 - pi_true) * math.log(1.0 - pi_true)))
        sweep[f"pi_{int(round(pi_true * 100)):02d}"] = {
            "true_prior": float(pi_true),
            "est_prior_mean": round(est_m, 4),
            "est_prior_std": round(float(ests_arr.std()), 4),
            "per_cohort_mae": round(float(np.mean(np.abs(ests_arr - pi_true))), 4),
            "per_cohort_rmse": round(float(np.sqrt(np.mean((ests_arr - pi_true) ** 2))), 4),
            "mean_bias": round(float(est_m - pi_true), 4),
            "brier_platt_unadapted": round(float(np.mean(br_platt)), 4),
            "brier_em": round(float(np.mean(br_em)), 4),
            "brier_prevalence_only_oracle": round(prev_oracle_brier, 4),
            "brier_prevalence_only_em": round(float(np.mean(br_prev_em)), 4),
            "logloss_platt_unadapted": round(float(np.mean(ll_platt)), 4),
            "logloss_em": round(float(np.mean(ll_em)), 4),
            "logloss_prevalence_only_oracle": round(prev_oracle_ll, 4),
        }
    errs_arr = np.asarray(all_errs, dtype=np.float64)
    summary = {
        "calibration_mode": "frozen_structure_disjoint_val_calib_1d_platt",
        "n_val_calib": int(len(cal_y_i)),
        "pi_cal_base": round(pi_cal, 4),
        "n_priors": int(len(priors)),
        "n_replicates_per_prior": int(n_rep),
        "n_total_cohorts": int(len(errs_arr)),
        "cohort_size": int(cohort_size),
        "true_per_cohort_mae": round(float(np.mean(np.abs(errs_arr))), 4),
        "pooled_rmse": round(float(np.sqrt(np.mean(errs_arr ** 2))), 4),
        "mean_signed_bias": round(float(np.mean(errs_arr)), 4),
        "mean_abs_bias_of_prior_means": round(float(np.mean(mean_abs_biases)), 4),
        "sweep": sweep,
    }
    return summary, p_cal_te, pl

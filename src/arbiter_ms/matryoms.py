"""MatryoMS v2: Nested-Prefix Spectrum-Molecule Bi-Encoder with GINE+CountFP Molecular Tower."""
from __future__ import annotations

import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger

from .scratch_encoder import ScratchEncoder

PREFIXES = (16, 32, 64, 128, 256, 512)
MAX_PK = 64
DIM_R1, DIM_R2, DIM_R3, DIM_MACCS, DIM_DESC = 1024, 2048, 1024, 167, 19
MOL_FEAT_DIM = DIM_R1 + DIM_R2 + DIM_R3 + DIM_MACCS + DIM_DESC

_ATOM_MAP = {6: 1, 7: 2, 8: 3, 16: 4, 15: 5, 9: 6, 17: 7, 35: 8, 53: 9, 5: 10, 14: 11, 11: 12, 19: 13, 1: 14}
_HYB_MAP = {
    Chem.rdchem.HybridizationType.SP: 1,
    Chem.rdchem.HybridizationType.SP2: 2,
    Chem.rdchem.HybridizationType.SP3: 3,
    Chem.rdchem.HybridizationType.SP3D: 4,
    Chem.rdchem.HybridizationType.SP3D2: 5,
}
_BOND_MAP = {
    Chem.rdchem.BondType.SINGLE: 0,
    Chem.rdchem.BondType.DOUBLE: 1,
    Chem.rdchem.BondType.TRIPLE: 2,
    Chem.rdchem.BondType.AROMATIC: 3,
}


def microlocal_geometry_loss(
    raw_emb: torch.Tensor,
    fp_bin_r2: torch.Tensor,
    prefixes: tuple[int, ...] = PREFIXES,
) -> torch.Tensor:
    """Parameter-free microlocal Morgan-Tanimoto Euclidean Pearson loss across nested Matryoshka prefixes."""
    with torch.autocast(device_type=raw_emb.device.type, enabled=False):
        z = raw_emb.float()
        fp = fp_bin_r2.detach().float()
        n = z.shape[0]
        if n < 4:
            return z.sum() * 0.0
        pairs = torch.triu_indices(n, n, offset=1, device=z.device)
        inter = (fp @ fp.T)[pairs[0], pairs[1]]
        bits = fp.sum(1)
        union = bits[pairs[0]] + bits[pairs[1]] - inter
        t_sim = torch.where(union > 0, inter / union.clamp_min(1.0), torch.ones_like(union))
        t_c = t_sim - t_sim.mean()
        t_var = t_c.square().mean()
        if t_var <= 1e-12:
            return z.sum() * 0.0
        t_std = torch.sqrt(t_var)

        losses = []
        for w in prefixes:
            u = F.normalize(z[:, :w], dim=-1, eps=1e-8)
            diff = u[pairs[0]] - u[pairs[1]]
            dist = torch.sqrt(diff.square().sum(-1).clamp_min(1e-12))
            d_c = dist - dist.mean()
            d_var = d_c.square().mean()
            if d_var > 1e-12:
                rho = (t_c * d_c).mean() / (t_std * torch.sqrt(d_var))
                losses.append(1.0 + rho)
            else:
                losses.append(z.new_zeros(()))
        return torch.stack(losses).mean()


def _featurize_graphs_chunk(smis: list[str]):
    RDLogger.DisableLog("rdApp.*")
    M = len(smis)
    atom_ptr = np.zeros(M + 1, dtype=np.int32)
    edge_ptr = np.zeros(M + 1, dtype=np.int32)
    ax_l, eu_l, ex_l = [], [], []
    a_off = e_off = 0
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s) if s else None
        if m is None or m.GetNumAtoms() == 0:
            ax_l.append(np.zeros((1, 8), dtype=np.uint8))
            a_off += 1
            atom_ptr[i + 1] = a_off
            edge_ptr[i + 1] = e_off
            continue
        Chem.RemoveStereochemistry(m)
        ri = m.GetRingInfo()
        na = m.GetNumAtoms()
        ax = np.zeros((na, 8), dtype=np.uint8)
        for j, a in enumerate(m.GetAtoms()):
            ax[j, 0] = _ATOM_MAP.get(a.GetAtomicNum(), 15)
            ax[j, 1] = min(a.GetTotalDegree(), 6)
            ax[j, 2] = max(0, min(a.GetFormalCharge() + 2, 4))
            ax[j, 3] = min(a.GetTotalNumHs(), 4)
            ax[j, 4] = _HYB_MAP.get(a.GetHybridization(), 0)
            ax[j, 5] = 1 if a.GetIsAromatic() else 0
            ax[j, 6] = 1 if a.IsInRing() else 0
            ax[j, 7] = min((sz for sz in (3, 4, 5, 6, 7, 8) if ri.IsAtomInRingOfSize(j, sz)), default=8) if a.IsInRing() else 0
        ax_l.append(ax)
        a_off += na

        nb = m.GetNumBonds()
        if nb > 0:
            eu = np.empty((nb, 2), dtype=np.int32)
            ex = np.empty((nb, 4), dtype=np.uint8)
            for bi, b in enumerate(m.GetBonds()):
                u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                eu[bi, 0], eu[bi, 1] = u, v
                bt = _BOND_MAP.get(b.GetBondType(), 0)
                in_r = 1 if b.IsInRing() else 0
                is_c = 1 if b.GetIsConjugated() else 0
                rot_exo = 1 if (bt == 0 and in_r == 0 and m.GetAtomWithIdx(u).GetDegree() > 1 and m.GetAtomWithIdx(v).GetDegree() > 1) else 0
                ex[bi] = (bt, is_c, in_r, rot_exo)
            eu_l.append(eu)
            ex_l.append(ex)
            e_off += nb
        atom_ptr[i + 1] = a_off
        edge_ptr[i + 1] = e_off

    return (
        np.concatenate(ax_l, axis=0) if ax_l else np.zeros((0, 8), dtype=np.uint8),
        atom_ptr,
        np.concatenate(eu_l, axis=0) if eu_l else np.zeros((0, 2), dtype=np.int32),
        np.concatenate(ex_l, axis=0) if ex_l else np.zeros((0, 4), dtype=np.uint8),
        edge_ptr,
    )


def build_csr_graphs_parallel(smis: list[str], workers: int = 8) -> dict[str, np.ndarray]:
    chunks = [smis[i : i + 2048] for i in range(0, len(smis), 2048)]
    if workers > 1 and len(chunks) > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            parts = list(ex.map(_featurize_graphs_chunk, chunks))
    else:
        parts = [_featurize_graphs_chunk(c) for c in chunks]
    a_ptrs, e_ptrs = [np.zeros(1, dtype=np.int32)], [np.zeros(1, dtype=np.int32)]
    a_off = e_off = 0
    for p in parts:
        a_ptrs.append(p[1][1:] + a_off)
        e_ptrs.append(p[4][1:] + e_off)
        a_off += int(p[1][-1])
        e_off += int(p[4][-1])
    return {
        "atom_x": np.concatenate([p[0] for p in parts], axis=0),
        "atom_ptr": np.concatenate(a_ptrs, axis=0),
        "edge_uv": np.concatenate([p[2] for p in parts], axis=0),
        "edge_x": np.concatenate([p[3] for p in parts], axis=0),
        "edge_ptr": np.concatenate(e_ptrs, axis=0),
    }


def slice_csr_batch(graphs: dict[str, np.ndarray], mids: np.ndarray):
    ax_all, ap_all = graphs["atom_x"], graphs["atom_ptr"]
    eu_all, ex_all, ep_all = graphs["edge_uv"], graphs["edge_x"], graphs["edge_ptr"]
    B = len(mids)
    ax_l, gid_l, eu_l, ex_l = [], [], [], []
    a_off = 0
    for bi, m in enumerate(mids):
        m = int(m)
        a0, a1 = int(ap_all[m]), int(ap_all[m + 1])
        e0, e1 = int(ep_all[m]), int(ep_all[m + 1])
        ax_l.append(ax_all[a0:a1])
        gid_l.append(np.full(a1 - a0, bi, dtype=np.int64))
        if e1 > e0:
            eu_l.append(eu_all[e0:e1] + a_off)
            ex_l.append(ex_all[e0:e1])
        a_off += a1 - a0
    atom_x = torch.from_numpy(np.concatenate(ax_l, axis=0))
    batch_idx = torch.from_numpy(np.concatenate(gid_l, axis=0))
    if eu_l:
        edge_uv = torch.from_numpy(np.concatenate(eu_l, axis=0).astype(np.int64))
        edge_x = torch.from_numpy(np.concatenate(ex_l, axis=0))
    else:
        edge_uv = torch.zeros((0, 2), dtype=torch.int64)
        edge_x = torch.zeros((0, 4), dtype=torch.uint8)
    return atom_x, batch_idx, edge_uv, edge_x, B


class GINELayer(nn.Module):
    def __init__(self, d: int = 256, drop: float = 0.05):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.ln = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))

    def forward(self, h: torch.Tensor, edge_uv: torch.Tensor, e_emb: torch.Tensor) -> torch.Tensor:
        hn = self.ln(h)
        agg = torch.zeros_like(hn)
        if edge_uv.numel() > 0:
            u, v = edge_uv[:, 0], edge_uv[:, 1]
            agg.index_add_(0, v, F.gelu(hn[u] + e_emb))
            agg.index_add_(0, u, F.gelu(hn[v] + e_emb))
        return h + self.mlp((1.0 + self.eps.to(hn.dtype)) * hn + agg)


class GINEGraphEncoder(nn.Module):
    def __init__(self, d: int = 256, n_layers: int = 4, out_dim: int = 512, drop: float = 0.05):
        super().__init__()
        self.a_embs = nn.ModuleList([
            nn.Embedding(16, d), nn.Embedding(7, d), nn.Embedding(5, d), nn.Embedding(5, d),
            nn.Embedding(6, d), nn.Embedding(2, d), nn.Embedding(2, d), nn.Embedding(9, d),
        ])
        self.e_embs = nn.ModuleList([nn.Embedding(4, d), nn.Embedding(2, d), nn.Embedding(2, d), nn.Embedding(2, d)])
        self.layers = nn.ModuleList([GINELayer(d=d, drop=drop) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d)
        self.attn_gate = nn.Linear(d, 1)
        self.readout = nn.Sequential(nn.Linear(3 * d, out_dim), nn.LayerNorm(out_dim), nn.GELU())

    def forward(self, atom_x, batch_idx, edge_uv, edge_x, B: int) -> torch.Tensor:
        ax = atom_x.long()
        h = sum(emb(ax[:, k]) for k, emb in enumerate(self.a_embs))
        e_emb = sum(emb(edge_x.long()[:, k]) for k, emb in enumerate(self.e_embs)).to(h.dtype) if edge_uv.numel() > 0 else h.new_zeros((0, h.shape[-1]))
        for lyr in self.layers:
            h = lyr(h, edge_uv, e_emb)
        h = self.norm(h)
        hf = h.float()

        cnt = torch.zeros(B, device=h.device, dtype=torch.float32)
        cnt.index_add_(0, batch_idx, torch.ones(len(batch_idx), device=h.device, dtype=torch.float32))
        h_mean = torch.zeros((B, h.shape[-1]), device=h.device, dtype=torch.float32)
        h_mean.index_add_(0, batch_idx, hf)
        h_mean = h_mean / cnt[:, None].clamp_min(1.0)

        h_max = torch.full((B, h.shape[-1]), -1e4, device=h.device, dtype=torch.float32)
        h_max.scatter_reduce_(0, batch_idx[:, None].expand_as(hf), hf, reduce="amax", include_self=True)
        h_max = torch.where(cnt[:, None] > 0, h_max, torch.zeros_like(h_max))

        a_logit = self.attn_gate(h).float().squeeze(-1)
        a_max = torch.full((B,), -1e4, device=h.device, dtype=torch.float32)
        a_max.scatter_reduce_(0, batch_idx, a_logit, reduce="amax", include_self=True)
        w = torch.exp((a_logit - a_max[batch_idx]).clamp(-20.0, 20.0))
        w_sum = torch.zeros(B, device=h.device, dtype=torch.float32)
        w_sum.index_add_(0, batch_idx, w)
        h_attn = torch.zeros((B, h.shape[-1]), device=h.device, dtype=torch.float32)
        h_attn.index_add_(0, batch_idx, hf * (w / w_sum[batch_idx].clamp_min(1e-8))[:, None])
        return self.readout(torch.cat([h_attn, h_mean, h_max], dim=-1).to(h.dtype))


class GINECountMolTower(nn.Module):
    def __init__(self, out_dim: int = 512, hidden: int = 1024, d_graph: int = 256, drop: float = 0.10):
        super().__init__()
        self.fp_inp = nn.Sequential(nn.Linear(MOL_FEAT_DIM, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop))
        self.fp_res1 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, hidden), nn.LayerNorm(hidden))
        self.fp_res2 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, hidden), nn.LayerNorm(hidden))
        self.gine = GINEGraphEncoder(d=d_graph, n_layers=4, out_dim=512, drop=0.05)
        self.fuse_in = nn.Sequential(nn.Linear(hidden + 512, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop))
        self.fuse_res = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, hidden), nn.LayerNorm(hidden))
        self.proj = nn.Linear(hidden, out_dim)

    def forward(self, fp_u8, desc, atom_x, batch_idx, edge_uv, edge_x, B: int) -> torch.Tensor:
        x_fp = torch.cat([torch.log1p(fp_u8.float()), desc.float()], dim=-1)
        h_fp = self.fp_inp(x_fp)
        h_fp = F.gelu(h_fp + self.fp_res1(h_fp))
        h_fp = F.gelu(h_fp + self.fp_res2(h_fp))
        h_g = self.gine(atom_x, batch_idx, edge_uv, edge_x, B)
        if self.training:
            r = torch.rand((B, 1), device=h_fp.device)
            h_fp = h_fp * (r >= 0.05).to(h_fp.dtype)
            h_g = h_g * ((r < 0.05) | (r >= 0.10)).to(h_g.dtype)
        h = self.fuse_in(torch.cat([h_fp, h_g], dim=-1))
        h = F.gelu(h + self.fuse_res(h))
        return self.proj(h)


class MatryoMSv2(nn.Module):
    def __init__(self, out_dim: int = 512, ssl_ckpt: Path | None = None):
        super().__init__()
        self.out_dim = out_dim
        self.spec_enc = ScratchEncoder(d=512, n_layers=6, n_heads=8, ff=2048, n_mz=96, n_gap=48, p=0.10, act="geglu")
        if ssl_ckpt is not None and ssl_ckpt.is_file():
            ck = torch.load(ssl_ckpt, map_location="cpu", weights_only=False)
            self.spec_enc.load_state_dict(ck.get("enc_state_dict", ck), strict=True)
        self.spec_proj = nn.Sequential(nn.Linear(512, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.15), nn.Linear(512, out_dim))
        self.mol_enc = GINECountMolTower(out_dim=out_dim, hidden=1024, d_graph=256, drop=0.15)
        self.logit_scales = nn.Parameter(torch.full((len(PREFIXES),), math.log(20.0)))

    def encode_spec(self, mz, it, npk, adduct, ce) -> torch.Tensor:
        ce_nan = torch.where(ce < 0, torch.full_like(ce, float("nan")), ce)
        meta = torch.stack([adduct.float(), torch.ones_like(ce), ce_nan], dim=-1)
        g, _ = self.spec_enc.run(mz[:, 1:], it[:, 1:], npk.long(), mz[:, 0], MAX_PK + 2, meta)
        return self.spec_proj(g)

    def encode_mol(self, fp_u8, desc, atom_x, batch_idx, edge_uv, edge_x, B: int) -> torch.Tensor:
        return self.mol_enc(fp_u8, desc, atom_x, batch_idx, edge_uv, edge_x, B)

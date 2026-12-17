"""SubFormDuel: 207K-parameter (206,669) 2D Peak x Candidate Axial Set Transformer over Cleavage Trees."""
from __future__ import annotations

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn as nn

H_MASS = 1.00782503
M_SUB = 48
NL_MASSES = np.array(
    [18.010565, 27.994915, 43.989829, 17.026549, 30.010565, 42.010565, 46.005479, 162.052823, 176.032088],
    dtype=np.float32,
)


def _extract_cleavage_subgraphs_one(smi: str) -> tuple[np.ndarray, np.ndarray]:
    """Extract up to 39 connected bond-cleavage subgraph masses + 9 common neutral-loss masses (total M_SUB=48)."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    masses = np.zeros(M_SUB, dtype=np.float32)
    valid = np.zeros(M_SUB, dtype=bool)
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None or m.GetNumAtoms() < 2 or m.GetNumAtoms() > 100:
        return masses, valid
    try:
        can = Chem.MolToSmiles(Chem.RemoveHs(m), canonical=True)
        m = Chem.MolFromSmiles(can)
        if m is None or m.GetNumAtoms() < 2 or m.GetNumAtoms() > 100:
            return masses, valid

        from pathdag.chemistry import enumerate_connected_subgraphs_dag

        k_real_cap = M_SUB - len(NL_MASSES)
        dag = enumerate_connected_subgraphs_dag(m, max_depth=2, max_broken_bonds=4, pool_cap=k_real_cap)
        mass0 = dag["pool"]["mass0"]
        k_real = min(k_real_cap, len(mass0))
        if k_real == 0:
            return masses, valid
        parent_m = float(mass0[0])
        masses[:k_real] = mass0[:k_real].astype(np.float32)
        valid[:k_real] = True
        nl_s = M_SUB - len(NL_MASSES)
        for j, nl_m in enumerate(NL_MASSES):
            pm_nl = parent_m - float(nl_m)
            if pm_nl > 15.0:
                masses[nl_s + j] = pm_nl
                valid[nl_s + j] = True
        return masses, valid
    except Exception:
        return masses, valid


def _sub_chunk_worker(smis: list[str]) -> tuple[np.ndarray, np.ndarray]:
    m_out = np.zeros((len(smis), M_SUB), dtype=np.float32)
    v_out = np.zeros((len(smis), M_SUB), dtype=bool)
    for i, s in enumerate(smis):
        m_out[i], v_out[i] = _extract_cleavage_subgraphs_one(s)
    return m_out, v_out


def extract_cleavage_subgraphs(smiles_list: list[str], workers: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Extract (N, 48) cleavage-subgraph neutral masses and validity masks for candidate SMILES."""
    if not smiles_list:
        return np.zeros((0, M_SUB), dtype=np.float32), np.zeros((0, M_SUB), dtype=bool)
    if workers <= 1 or len(smiles_list) < 32:
        return _sub_chunk_worker(smiles_list)
    chunks = [smiles_list[i : i + 128] for i in range(0, len(smiles_list), 128)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        parts = list(ex.map(_sub_chunk_worker, chunks))
    return np.concatenate([p[0] for p in parts], axis=0), np.concatenate([p[1] for p in parts], axis=0)


class SubFormDuel(nn.Module):
    """Lightweight 2D Axial Set Transformer comparing candidate cleavage-tree subgraphs at multiple mass tolerances."""

    def __init__(self, in_dim: int = 14, d: int = 64, n_layers: int = 3, n_heads: int = 4):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, d), nn.LayerNorm(d), nn.GELU())
        self.pk_blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(d_model=d, nhead=n_heads, dim_feedforward=2 * d, dropout=0.1, activation="gelu", batch_first=True)
            for _ in range(n_layers)
        )
        self.cand_blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(d_model=d, nhead=n_heads, dim_feedforward=2 * d, dropout=0.1, activation="gelu", batch_first=True)
            for _ in range(n_layers)
        )
        self.out = nn.Sequential(nn.LayerNorm(d + 6), nn.Linear(d + 6, d), nn.GELU(), nn.Linear(d, 1))

    def forward(
        self,
        pk_neut: torch.Tensor,
        pk_it: torch.Tensor,
        pk_pad: torch.Tensor,
        sub_mass: torch.Tensor,
        sub_valid: torch.Tensor,
    ) -> torch.Tensor:
        """Args: pk_neut (B, P), pk_it (B, P), pk_pad (B, P), sub_mass (B, K, M), sub_valid (B, K, M). Returns (B, K)."""
        B, K, M = sub_mass.shape
        P = pk_neut.shape[1]
        pn = pk_neut[:, None, :, None].float()
        sm = sub_mass[:, :, None, :].float()
        sv = sub_valid[:, :, None, :]

        dm = (pn - sm).abs()
        tol5 = (5e-6 * pn).clamp_min(0.002)
        tol12 = (12e-6 * pn).clamp_min(0.005)
        tol25 = (25e-6 * pn).clamp_min(0.012)
        h1 = (dm - H_MASS).abs()
        h2 = (dm - 2.0 * H_MASS).abs()

        def _best(x: torch.Tensor, tol: torch.Tensor) -> torch.Tensor:
            v = torch.exp(-0.5 * (x / tol).clamp_max(10.0).square())
            return (v * sv.float()).amax(dim=-1)

        e5, e12, e25 = _best(dm, tol5), _best(dm, tol12), _best(dm, tol25)
        eh1, eh2 = _best(h1, tol12), _best(h2, tol25)
        rel5 = e5 - e5.mean(dim=1, keepdim=True)
        rel12 = e12 - e12.mean(dim=1, keepdim=True)
        rel25 = e25 - e25.mean(dim=1, keepdim=True)
        pi_e = pk_it[:, None, :].expand(B, K, P).float()
        pm_e = pk_neut[:, None, :].expand(B, K, P).float() / 500.0
        pv_e = (~pk_pad[:, None, :]).expand(B, K, P).float()
        unexpl = (1.0 - torch.maximum(e25, eh1)) * pv_e
        n_sub_f = (sub_valid.float().sum(dim=-1, keepdim=True) / float(M)).expand(B, K, P)
        is_max12 = (e12 >= e12.amax(dim=1, keepdim=True) - 1e-4).float() * pv_e

        x = torch.stack(
            [e5, e12, e25, eh1, eh2, rel5, rel12, rel25, pi_e.sqrt(), torch.log1p(pi_e * 100.0) / 5.0, pm_e, unexpl, n_sub_f, is_max12],
            dim=-1,
        )
        h = self.inp(x)
        pp_flat = pk_pad[:, None, :].expand(B, K, P).reshape(B * K, P).clone()
        pp_flat[:, 0] = False

        for pb, cb in zip(self.pk_blocks, self.cand_blocks):
            h = pb(h.reshape(B * K, P, -1), src_key_padding_mask=pp_flat).view(B, K, P, -1)
            h = cb(h.permute(0, 2, 1, 3).reshape(B * P, K, -1)).view(B, P, K, -1).permute(0, 2, 1, 3)

        w = pi_e.sqrt() * pv_e
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        h_pool = (h * w.unsqueeze(-1)).sum(dim=2)
        g_stats = torch.stack(
            [
                (e5 * w).sum(dim=-1),
                (e12 * w).sum(dim=-1),
                (e25 * w).sum(dim=-1),
                (eh1 * w).sum(dim=-1),
                (unexpl * w).sum(dim=-1),
                (is_max12 * w).sum(dim=-1),
            ],
            dim=-1,
        )
        return self.out(torch.cat([h_pool, g_stats], dim=-1)).squeeze(-1)

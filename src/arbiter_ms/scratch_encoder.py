"""Log-Period Fourier MS/MS Spectrum Transformer and Hierarchical Masked-Peak SSL Head."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

N_ADDUCT = 35


def log_period_fourier(x: torch.Tensor, periods: torch.Tensor) -> torch.Tensor:
    """High-precision (FP64 phase wrap) multi-scale Fourier features for m/z and neutral-loss gaps."""
    with torch.autocast("cuda", enabled=False):
        ph = torch.remainder(x.double()[..., None] / periods, 1.0).float() * (2.0 * math.pi)
        return torch.cat([torch.cos(ph), torch.sin(ph)], dim=-1)


class TransformerBlock(nn.Module):
    def __init__(self, d: int, h: int, ff: int, p: float, act: str = "geglu"):
        super().__init__()
        self.h = h
        self.p = p
        self.act = act
        self.hd = d // h
        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.f1 = nn.Linear(d, 2 * ff if act == "geglu" else ff)
        self.f2 = nn.Linear(ff, d)

    def forward(self, x: torch.Tensor, kmask: torch.Tensor) -> torch.Tensor:
        b, L, d = x.shape
        qkv = self.qkv(self.n1(x))
        q = qkv[..., :d].view(b, L, self.h, self.hd).transpose(1, 2)
        k, v = qkv[..., d:].view(b, L, 2, self.h, self.hd).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=kmask, dropout_p=self.p if self.training else 0.0)
        x = x + F.dropout(self.o(a.transpose(1, 2).reshape(b, L, d)), self.p, self.training)
        y = self.f1(self.n2(x))
        if self.act == "geglu":
            half = y.shape[-1] // 2
            y = F.gelu(y[..., :half]) * y[..., half:]
        else:
            y = F.gelu(y)
        return x + F.dropout(self.f2(F.dropout(y, self.p, self.training)), self.p, self.training)


class ScratchEncoder(nn.Module):
    """MS/MS Transformer encoding peak m/z, neutral-loss gaps, intensities, and optional metadata."""

    def __init__(
        self,
        d: int = 512,
        n_layers: int = 6,
        n_heads: int = 8,
        ff: int = 2048,
        n_mz: int = 96,
        n_gap: int = 48,
        p: float = 0.10,
        act: str = "geglu",
    ):
        super().__init__()
        self.d = d
        self.h = n_heads
        self.register_buffer("p_mz", torch.logspace(math.log10(1e-2), math.log10(2e3), n_mz, dtype=torch.float64))
        self.register_buffer("p_gap", torch.logspace(math.log10(2e-3), math.log10(2e3), n_gap, dtype=torch.float64))
        self.inp = nn.Linear(2 * n_mz + 2 * n_gap + 2, d)
        self.ttype = nn.Embedding(4, d)
        self.adduct = nn.Embedding(N_ADDUCT + 1, d)
        self.pol = nn.Embedding(3, d)
        self.ce = nn.Linear(1, d)
        self.ce_missing = nn.Embedding(2, d)
        self.blocks = nn.ModuleList([TransformerBlock(d, n_heads, ff, p, act=act) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d)
        self.ph = n_heads
        self.pq = nn.Parameter(torch.randn(self.ph, d // self.ph) * 0.02)
        self.pk = nn.Linear(d, d)
        self.pv = nn.Linear(d, d)
        self.pn = nn.LayerNorm(d)
        for m in (self.ttype, self.adduct, self.pol, self.ce_missing):
            nn.init.normal_(m.weight, std=0.02)

    def run(
        self,
        mz: torch.Tensor,
        it: torch.Tensor,
        npk: torch.Tensor,
        prec: torch.Tensor,
        L: int,
        meta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = mz.shape[0]
        dev = mz.device
        ar = torch.arange(L, device=dev)
        w = min(L - 2, mz.shape[1])
        tm = torch.zeros(b, L, device=dev)
        ti = torch.zeros(b, L, device=dev)
        tm[:, 1 : w + 1] = mz[:, :w]
        ti[:, 1 : w + 1] = it[:, :w]

        peak = (ar[None] >= 1) & (ar[None] <= npk[:, None])
        real = ar[None] <= npk[:, None]
        pmask = prec < 0
        masked = peak & (tm < 0)
        vis = peak & ~masked
        pm = torch.where(pmask, torch.zeros_like(prec), prec)
        tm[:, 0] = pm

        f_mz = log_period_fourier(tm, self.p_mz) * (vis | ((ar[None] == 0) & ~pmask[:, None]))[..., None]
        f_gap = log_period_fourier(pm[:, None] - tm, self.p_gap) * (vis & ~pmask[:, None])[..., None]
        li = torch.where(peak, torch.log(ti.clamp_min(0) + 1e-8), torch.zeros_like(ti))
        ri = torch.where(peak, ti, torch.zeros_like(ti))
        x = self.inp(torch.cat([f_mz, f_gap, ri[..., None], li[..., None] / 10.0], dim=-1))

        tt = torch.where(ar[None] == 0, torch.where(pmask[:, None], 3, 0), torch.where(masked, 2, 1))
        x = x + self.ttype(tt)
        ad = meta[:, 0].long()
        ad = torch.where(ad < 0, N_ADDUCT, ad)
        pol = torch.where(meta[:, 1] > 0, 1, torch.where(meta[:, 1] < 0, 2, 0)).long()
        cem = torch.isnan(meta[:, 2])
        ce = torch.where(cem, torch.zeros_like(meta[:, 2]), meta[:, 2] / 100.0)
        x[:, 0] = (
            x[:, 0]
            + self.adduct(ad)
            + self.pol(pol)
            + torch.where(cem[:, None], 0.0, self.ce(ce[:, None]))
            + self.ce_missing(cem.long())
        )
        x = x * real[..., None]
        kmask = real[:, None, None, :]
        for blk in self.blocks:
            x = blk(x, kmask)
        H = self.norm(x)
        hd = self.d // self.ph
        k = self.pk(self.pn(H)).view(b, L, self.ph, hd).transpose(1, 2)
        v = self.pv(H).view(b, L, self.ph, hd).transpose(1, 2)
        q = self.pq[None, :, None, :].expand(b, -1, 1, -1).to(k.dtype)
        g = F.scaled_dot_product_attention(q, k, v, attn_mask=kmask).reshape(b, self.d)
        return g, H


class MassHeadTree(nn.Module):
    """Hierarchical 3-level 0.05 Da masked-peak mass + 1 Da neutral-loss self-supervised prediction head."""

    def __init__(self, d: int = 512, w_nl: float = 0.5, de: int = 64):
        super().__init__()
        self.l1 = nn.Linear(d, 1000)
        self.e1 = nn.Embedding(1000, de)
        self.l2 = nn.Linear(d + de, 5)
        self.e2 = nn.Embedding(5000, de)
        self.l3 = nn.Linear(d + de, 4)
        self.nl = nn.Linear(d, 1000)
        self.w_nl = w_nl

    def loss(self, h: torch.Tensor, t: torch.Tensor):
        h = h.float()
        mz, nl = t[:, 0], t[:, 1]
        v = (mz > 0.0) & (mz <= 1000.0)
        f = torch.round(mz / 0.05).long().clamp(0, 19999)
        a1, a2, a3 = f // 20, (f % 20) // 4, f % 4
        h, a1, a2, a3, f = h[v], a1[v], a2[v], a3[v], f[v]
        if len(h) == 0:
            z = t.sum() * 0.0
            return z, z.detach(), {}
        o1 = self.l1(h).float()
        o2 = self.l2(torch.cat([h, self.e1(a1).to(h.dtype)], dim=-1)).float()
        o3 = self.l3(torch.cat([h, self.e2(a1 * 5 + a2).to(h.dtype)], dim=-1)).float()
        c1, c2, c3 = F.cross_entropy(o1, a1), F.cross_entropy(o2, a2), F.cross_entropy(o3, a3)
        nl_v = nl[v]
        vn = (nl_v >= -0.5) & (nl_v < 999.5)
        cn = F.cross_entropy(self.nl(h).float()[vn], nl_v.round().long().clamp(0, 999)[vn]) if vn.any() else h.sum() * 0.0
        with torch.no_grad():
            p1 = o1.argmax(dim=1)
            p2 = self.l2(torch.cat([h, self.e1(p1).to(h.dtype)], dim=-1)).argmax(dim=1)
            p3 = self.l3(torch.cat([h, self.e2(p1 * 5 + p2).to(h.dtype)], dim=-1)).argmax(dim=1)
            full = ((p1 * 20 + p2 * 4 + p3) == f).float().mean()
        return c1 + c2 + c3 + self.w_nl * cn, full, {
            "mass_l1_acc": (p1 == a1).float().mean(),
            "mass_ce1": c1.detach(),
            "mass_nl_ce": cn.detach(),
        }

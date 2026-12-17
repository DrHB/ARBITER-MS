"""Standalone end-to-end ARBITER-MS inference pipeline (MatryoMS v2 -> SubFormDuel -> PathDAG CEMix -> SpecSet)."""
from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .matryoms import (
    DIM_DESC,
    DIM_MACCS,
    DIM_R1,
    DIM_R2,
    DIM_R3,
    MAX_PK,
    MatryoMSv2,
    build_csr_graphs_parallel,
    slice_csr_batch,
)
from .specset import (
    N_OBS_PK,
    N_TOT_PK,
    PK_FEAT_DIM,
    SpecSetScratch,
    apply_platt_calibrator,
    apply_saerens_em,
    augment_bag_features,
    build_ce_aligned_pred_spectrum,
    build_peak_cand_matrix,
    predict_logits_eval,
)
from .subformduel import SubFormDuel, extract_cleavage_subgraphs

DEFAULT_HF_REPO_ID = "Asimo/ARBITER-MS"
DEFAULT_PATHDAG_REPO_ID = "Asimo/PathDAG"
DEFAULT_PATHDAG_VARIANT = "v2-isocl"
CE_GRID_5 = (12.0, 24.0, 38.0, 55.0, 75.0)
ADDUCT_ID_MAP = {"[M+H]+": 0, "[M+Na]+": 1}
ADDUCT_SHIFT_DA = {"[M+H]+": 1.0072765, "[M+Na]+": 22.989218}


def _featurize_mol_fp_desc(smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Compute Count-Morgan (r=1/2/3) + MACCS + 19 descriptors + canonical 2D SMILES for MatryoMS v2."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    g1 = rdFingerprintGenerator.GetMorganGenerator(radius=1, includeChirality=False, fpSize=DIM_R1)
    g2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, includeChirality=False, fpSize=DIM_R2)
    g3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, includeChirality=False, fpSize=DIM_R3)
    el_map = {6: 0, 1: 1, 7: 2, 8: 3, 15: 4, 16: 5, 9: 6, 17: 7, 35: 8, 53: 9}
    o1, o2, o3 = DIM_R1, DIM_R1 + DIM_R2, DIM_R1 + DIM_R2 + DIM_R3

    n = len(smiles_list)
    fp = np.zeros((n, DIM_R1 + DIM_R2 + DIM_R3 + DIM_MACCS), dtype=np.uint8)
    desc = np.zeros((n, DIM_DESC), dtype=np.float16)
    cans: list[str] = []
    for i, smi in enumerate(smiles_list):
        m = Chem.MolFromSmiles(smi) if smi else None
        if m is None:
            cans.append("")
            continue
        fp[i, :o1] = np.minimum(g1.GetCountFingerprintAsNumPy(m), 255).astype(np.uint8)
        fp[i, o1:o2] = np.minimum(g2.GetCountFingerprintAsNumPy(m), 255).astype(np.uint8)
        fp[i, o2:o3] = np.minimum(g3.GetCountFingerprintAsNumPy(m), 255).astype(np.uint8)
        fp[i, o3:] = np.asarray(MACCSkeys.GenMACCSKeys(m), dtype=np.uint8)
        el = [0] * 10
        for a in m.GetAtoms():
            z = a.GetAtomicNum()
            if z in el_map:
                el[el_map[z]] += 1
            el[1] += a.GetTotalNumHs()
        desc[i] = np.asarray(
            [
                Descriptors.ExactMolWt(m) / 500.0,
                m.GetNumHeavyAtoms() / 50.0,
                Descriptors.RingCount(m) / 10.0,
                Descriptors.NumAromaticRings(m) / 6.0,
                Descriptors.TPSA(m) / 150.0,
                Descriptors.MolLogP(m) / 5.0,
                Descriptors.NumHDonors(m) / 10.0,
                Descriptors.NumHAcceptors(m) / 10.0,
                Descriptors.NumRotatableBonds(m) / 15.0,
                *[c / 30.0 for c in el],
            ],
            dtype=np.float16,
        )
        m2 = Chem.Mol(m)
        Chem.RemoveStereochemistry(m2)
        cans.append(Chem.MolToSmiles(m2, canonical=True, isomericSmiles=False))
    return fp, desc, cans


def _pack_spectrum(
    peaks: np.ndarray | list[tuple[float, float]] | tuple[np.ndarray, np.ndarray],
    precursor_mz: float,
    adduct: str = "[M+H]+",
    ce: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse peaks into MatryoMS/SubFormDuel arrays plus raw (mz, intensity) vectors."""
    if isinstance(peaks, tuple) and len(peaks) == 2 and np.ndim(peaks[0]) == 1:
        mz_raw = np.asarray(peaks[0], dtype=np.float64)
        it_raw = np.asarray(peaks[1], dtype=np.float64)
    else:
        arr = np.asarray(peaks, dtype=np.float64)
        if arr.size == 0:
            mz_raw, it_raw = np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        else:
            if arr.ndim != 2 or arr.shape[1] != 2:
                raise ValueError("peaks must be an (N, 2) array/list of (m/z, intensity) pairs or a (mz, intensity) tuple")
            mz_raw, it_raw = arr[:, 0], arr[:, 1]

    mz_a = np.zeros((1, MAX_PK + 1), dtype=np.float32)
    it_a = np.zeros((1, MAX_PK + 1), dtype=np.float32)
    npk_a = np.zeros(1, dtype=np.int16)
    add_a = np.array([ADDUCT_ID_MAP.get(adduct, 0)], dtype=np.int8)
    ce_a = np.array([float(ce) if ce is not None and np.isfinite(ce) else -1.0], dtype=np.float32)
    mz_a[0, 0] = float(precursor_mz)
    it_a[0, 0] = 1.1

    keep = np.isfinite(mz_raw) & np.isfinite(it_raw) & (mz_raw > 0.0) & (mz_raw < 1500.0) & (it_raw > 0.0)
    mk, ik = mz_raw[keep], it_raw[keep]
    if len(mk) > 0:
        ik = ik / max(float(ik.max()), 1e-8)
        if len(mk) > MAX_PK:
            tp = np.argpartition(ik, -MAX_PK)[-MAX_PK:]
            mk, ik = mk[tp], ik[tp]
        oo = np.argsort(mk)
        k_ = len(oo)
        mz_a[0, 1 : k_ + 1] = mk[oo].astype(np.float32)
        it_a[0, 1 : k_ + 1] = ik[oo].astype(np.float32)
        npk_a[0] = k_
    return mz_a, it_a, npk_a, add_a, ce_a, mz_raw[keep], it_raw[keep]


def _zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-6) if len(x) > 1 else np.zeros_like(x)


class ARBITERPipeline:
    """End-to-end 100%-scratch ARBITER-MS candidate ranking and open-set absence detection pipeline."""

    def __init__(
        self,
        matryoms_ckpt: str | Path,
        subformduel_ckpt: str | Path,
        specset_ckpt: str | Path,
        pathdag_predictor: Any,
        track: str = "mass",
        device: str | None = None,
    ):
        if device is None or device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.track = str(track).lower()
        self.pathdag = pathdag_predictor

        # 1. MatryoMS v2
        ck_m = torch.load(matryoms_ckpt, map_location="cpu", weights_only=False)
        self.matryoms = MatryoMSv2(out_dim=int(ck_m.get("config", {}).get("out_dim", 512)), ssl_ckpt=None).to(self.device)
        self.matryoms.load_state_dict(ck_m["state_dict"], strict=True)
        self.matryoms.eval()

        # 2. SubFormDuel
        ck_s = torch.load(subformduel_ckpt, map_location="cpu", weights_only=False)
        scfg = ck_s.get("config", {})
        self.subformduel = SubFormDuel(
            in_dim=int(scfg.get("in_dim", 14)),
            d=int(scfg.get("d", 64)),
            n_layers=int(scfg.get("n_layers", 3)),
            n_heads=int(scfg.get("n_heads", 4)),
        ).to(self.device)
        self.subformduel.load_state_dict(ck_s["state_dict"], strict=True)
        self.subformduel.eval()

        # 3. SpecSet
        ck_ss = torch.load(specset_ckpt, map_location="cpu", weights_only=False)
        sscfg = ck_ss.get("config", {})
        self.k_bag = int(sscfg.get("k_bag", 16))
        self.specset = SpecSetScratch(
            f_dim=int(sscfg.get("f_dim", 16)),
            pk_dim=int(sscfg.get("pk_dim", PK_FEAT_DIM)),
            d_pk=int(sscfg.get("d_pk", 64)),
            d_c=int(sscfg.get("d_c", 128)),
            n_axial=int(sscfg.get("n_axial", 3)),
            use_falsif=bool(sscfg.get("use_falsif", True)),
        ).to(self.device)
        self.specset.load_state_dict(ck_ss["state_dict"], strict=True)
        self.specset.eval()

        cn = ck_ss["channel_norm"]
        self.mu = np.asarray(cn["mu"], dtype=np.float32)
        self.sd = np.asarray(cn["sd"], dtype=np.float32)
        self.platt = dict(ck_ss["platt_calibrator"])

        assert all(not m.training for m in self.matryoms.modules())
        assert all(not m.training for m in self.subformduel.modules())
        assert all(not m.training for m in self.specset.modules())

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = DEFAULT_HF_REPO_ID,
        track: str = "mass",
        pathdag_repo: str = DEFAULT_PATHDAG_REPO_ID,
        pathdag_variant: str = DEFAULT_PATHDAG_VARIANT,
        device: str | None = None,
        revision: str | None = None,
        token: str | bool | None = None,
        cache_dir: str | Path | None = None,
    ) -> ARBITERPipeline:
        """Download stripped inference weights from HuggingFace Hub (ARBITER-MS + companion PathDAG)."""
        track_l = str(track).lower()
        if track_l not in ("mass", "formula"):
            raise ValueError(f"Unknown track {track!r}; expected 'mass' or 'formula'")
        from huggingface_hub import hf_hub_download
        from pathdag import PathDAGPredictor

        cdir = str(cache_dir) if cache_dir is not None else None
        mat_p = hf_hub_download(repo_id=repo_id, filename="matryoms_v2.pt", revision=revision, token=token, cache_dir=cdir)
        sfd_p = hf_hub_download(repo_id=repo_id, filename="subformduel.pt", revision=revision, token=token, cache_dir=cdir)
        ss_p = hf_hub_download(repo_id=repo_id, filename=f"specset_{track_l}.pt", revision=revision, token=token, cache_dir=cdir)
        pd_pred = PathDAGPredictor.from_pretrained(
            repo_id=pathdag_repo,
            variant=pathdag_variant,
            device=device,
            token=token,
            cache_dir=cache_dir,
        )
        return cls(mat_p, sfd_p, ss_p, pathdag_predictor=pd_pred, track=track_l, device=device)

    @torch.inference_mode()
    def _encode_candidates_matryoms(self, candidate_smiles: list[str], batch_size: int = 256) -> np.ndarray:
        fp, desc, cans = _featurize_mol_fp_desc(candidate_smiles)
        graphs = build_csr_graphs_parallel(cans, workers=1)
        use_bf16 = self.device.type == "cuda"
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()
        outs = []
        n = len(candidate_smiles)
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            idx = np.arange(s, e, dtype=np.int64)
            ax, bidx, euv, ex, B_ = slice_csr_batch(graphs, idx)
            with ctx:
                zm = self.matryoms.encode_mol(
                    torch.from_numpy(fp[s:e]).to(self.device),
                    torch.from_numpy(desc[s:e]).to(self.device),
                    ax.to(self.device),
                    bidx.to(self.device),
                    euv.to(self.device),
                    ex.to(self.device),
                    B_,
                )
            outs.append(zm.float().cpu().numpy())
        return np.concatenate(outs, axis=0) if outs else np.zeros((0, 512), dtype=np.float32)

    @torch.inference_mode()
    def rank(
        self,
        peaks: np.ndarray | list[tuple[float, float]] | tuple[np.ndarray, np.ndarray],
        precursor_mz: float,
        candidate_smiles: list[str],
        ce: float | None = None,
        adduct: str = "[M+H]+",
        instrument: str = "Orbitrap",
        top_k_sfd: int = 48,
        top_k_sim: int = 16,
        sim_instrument: str = "unknown",
        zero_unobserved_peaks: bool = False,
        return_diagnostics: bool = False,
    ) -> dict[str, Any]:
        """Rank candidate SMILES for a single MS/MS spectrum and estimate open-set absence probability."""
        from pathdag.cemix import cemix_simplex, parse_observed_spectrum

        n_c = len(candidate_smiles)
        if n_c == 0:
            p_raw = 1.0
            return {
                "track": self.track,
                "precursor_mz": float(precursor_mz),
                "adduct": adduct,
                "instrument": instrument,
                "p_absent": p_raw,
                "p_absent_platt": float(apply_platt_calibrator(p_raw, self.platt)),
                "n_candidates": 0,
                "n_shortlist_stage2": 0,
                "n_shortlist_stage3": 0,
                "candidates": [],
            }

        mz_a, it_a, npk_a, add_a, ce_a, mz_raw, it_raw = _pack_spectrum(peaks, precursor_mz, adduct=adduct, ce=ce)
        use_bf16 = self.device.type == "cuda"
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()

        # Stage 1: MatryoMS v2 (32-d & 512-d)
        with ctx:
            zs = self.matryoms.encode_spec(
                torch.from_numpy(mz_a).to(self.device),
                torch.from_numpy(it_a).to(self.device),
                torch.from_numpy(npk_a).to(self.device),
                torch.from_numpy(add_a).to(self.device).long(),
                torch.from_numpy(ce_a).to(self.device),
            ).float().cpu().numpy()[0]
        zm = self._encode_candidates_matryoms(candidate_smiles)
        zs32 = zs[:32] / (np.linalg.norm(zs[:32]) + 1e-8)
        zm32 = zm[:, :32] / (np.linalg.norm(zm[:, :32], axis=1, keepdims=True) + 1e-8)
        zs512 = zs / (np.linalg.norm(zs) + 1e-8)
        zm512 = zm / (np.linalg.norm(zm, axis=1, keepdims=True) + 1e-8)
        s32 = (zm32 @ zs32).astype(np.float32)
        s512 = (zm512 @ zs512).astype(np.float32)

        # Stage 2: SubFormDuel on Top-48 by 512-d cosine
        k48 = min(int(top_k_sfd), n_c)
        ord48 = np.argsort(-s512, kind="mergesort")[:k48]
        t48_smis = [candidate_smiles[int(i)] for i in ord48]
        sub_m, sub_v = extract_cleavage_subgraphs(t48_smis, workers=1)

        pad = torch.arange(MAX_PK + 1, device=self.device)[None] > torch.from_numpy(npk_a).to(self.device)[:, None]
        shift = float(ADDUCT_SHIFT_DA.get(adduct, 1.0072765))
        pk_n = (torch.from_numpy(mz_a[:, 1:41]).to(self.device) - shift).clamp_min(0.0)
        with ctx:
            sfd_48 = (
                self.subformduel(
                    pk_n,
                    torch.from_numpy(it_a[:, 1:41]).to(self.device),
                    pad[:, 1:41],
                    torch.from_numpy(sub_m[None]).to(self.device),
                    torch.from_numpy(sub_v[None]).to(self.device),
                )
                .float()
                .cpu()
                .numpy()[0]
            )
        xm_48 = (0.55 * _zscore(s512[ord48]) + 0.45 * _zscore(sfd_48)).astype(np.float32)

        # Stage 3: PathDAG v2 + IsoCL 5-CE CEMix on Top-16
        k16 = min(int(top_k_sim), self.k_bag, k48)
        ord16_local = np.argsort(-xm_48, kind="mergesort")[:k16]
        ord16_global = ord48[ord16_local]
        t16_smis = [candidate_smiles[int(i)] for i in ord16_global]

        smis_5, ces_5, ins_5 = [], [], []
        for smi in t16_smis:
            for ev in CE_GRID_5:
                smis_5.append(smi)
                ces_5.append(ev)
                ins_5.append(sim_instrument)
        preds_flat = self.pathdag.predict_spectra(
            smis_5, ces_5, instruments=ins_5, top_k=96, return_exact=False, workers=1
        )
        ce5_bags = [preds_flat[i * 5 : (i + 1) * 5] for i in range(k16)]
        obs = parse_observed_spectrum(mz_raw, it_raw)
        cemix_16, alpha_star = cemix_simplex(ce5_bags, obs)

        # Stage 4: SpecSet 2D axial arbitration
        raw_bag = np.zeros((1, self.k_bag, 4), dtype=np.float32)
        cm_bag = np.zeros((1, self.k_bag), dtype=bool)
        for j in range(k16):
            gi = int(ord16_global[j])
            li = int(ord16_local[j])
            raw_bag[0, j, 0] = s32[gi]
            raw_bag[0, j, 1] = s512[gi]
            raw_bag[0, j, 2] = sfd_48[li]
            raw_bag[0, j, 3] = float(cemix_16[j])
            cm_bag[0, j] = True

        c_preds: list[Any] = [build_ce_aligned_pred_spectrum(ce5_bags[j], obs) for j in range(k16)]
        while len(c_preds) < self.k_bag:
            c_preds.append(None)
        pk_mat = build_peak_cand_matrix(obs, c_preds, valid_mask=cm_bag[0])[None]
        if zero_unobserved_peaks:
            pk_mat[:, :, N_OBS_PK:, :] = 0.0

        X_bag = augment_bag_features(raw_bag, self.mu, self.sd, cand_mask=cm_bag)
        logits = predict_logits_eval(self.specset, X_bag, pk_mat, cm_bag, device=self.device, use_bf16=False)[0]
        ex = np.exp(logits - logits.max())
        probs = ex / (ex.sum() + 1e-12)
        p_absent = float(probs[self.k_bag])
        p_absent_platt = float(apply_platt_calibrator(p_absent, self.platt))

        # Assemble ranked candidate list (Top-16 by SpecSet logit, remainder by Stage-2/Stage-1)
        in16 = {int(ord16_global[j]): j for j in range(k16)}
        in48 = {int(ord48[i]): i for i in range(k48)}
        ranked_entries: list[dict[str, Any]] = []

        order_16 = np.argsort(-logits[:k16], kind="mergesort")
        for j in order_16:
            gi = int(ord16_global[int(j)])
            li = int(ord16_local[int(j)])
            ranked_entries.append(
                {
                    "smiles": candidate_smiles[gi],
                    "score": round(float(logits[int(j)]), 6),
                    "posterior_prob": round(float(probs[int(j)]), 6),
                    "stage": "specset",
                    "channels": {
                        "mat32": round(float(s32[gi]), 6),
                        "mat512": round(float(s512[gi]), 6),
                        "subformduel": round(float(sfd_48[li]), 6),
                        "cemix": round(float(cemix_16[int(j)]), 6),
                    },
                }
            )

        rem48 = [i for i in np.argsort(-xm_48, kind="mergesort") if int(ord48[int(i)]) not in in16]
        for li in rem48:
            gi = int(ord48[int(li)])
            ranked_entries.append(
                {
                    "smiles": candidate_smiles[gi],
                    "score": round(float(xm_48[int(li)]), 6),
                    "posterior_prob": 0.0,
                    "stage": "subformduel",
                    "channels": {
                        "mat32": round(float(s32[gi]), 6),
                        "mat512": round(float(s512[gi]), 6),
                        "subformduel": round(float(sfd_48[int(li)]), 6),
                        "cemix": None,
                    },
                }
            )

        rem_all = [int(i) for i in np.argsort(-s512, kind="mergesort") if int(i) not in in48]
        for gi in rem_all:
            ranked_entries.append(
                {
                    "smiles": candidate_smiles[gi],
                    "score": round(float(s512[gi]), 6),
                    "posterior_prob": 0.0,
                    "stage": "matryoms",
                    "channels": {
                        "mat32": round(float(s32[gi]), 6),
                        "mat512": round(float(s512[gi]), 6),
                        "subformduel": None,
                        "cemix": None,
                    },
                }
            )

        for rnk, item in enumerate(ranked_entries, start=1):
            item["rank"] = rnk

        result: dict[str, Any] = {
            "track": self.track,
            "precursor_mz": float(precursor_mz),
            "adduct": adduct,
            "instrument": instrument,
            "p_absent": round(p_absent, 6),
            "p_absent_platt": round(p_absent_platt, 6),
            "n_candidates": int(n_c),
            "n_shortlist_stage2": int(k48),
            "n_shortlist_stage3": int(k16),
            "candidates": ranked_entries,
        }
        if return_diagnostics:
            result["diagnostics"] = {
                "cemix_energy_weights": [round(float(x), 5) for x in alpha_star],
                "ce_grid_ev": list(CE_GRID_5),
                "sim_instrument": sim_instrument,
                "zero_unobserved_peaks": bool(zero_unobserved_peaks),
            }
        return result

    def apply_saerens_em(
        self,
        results_or_p_absent: list[dict[str, Any]] | np.ndarray | list[float],
        max_iter: int = 80,
        tol: float = 1e-6,
    ) -> dict[str, Any]:
        """Adapt frozen dev-set Platt absence probabilities across an unlabeled target cohort via Saerens EM."""
        if len(results_or_p_absent) > 0 and isinstance(results_or_p_absent[0], dict):
            p_cal = np.array([float(r["p_absent_platt"]) for r in results_or_p_absent], dtype=np.float64)
        else:
            p_cal = np.asarray(results_or_p_absent, dtype=np.float64)
        return apply_saerens_em(p_cal, pi_train=float(self.platt["pi_cal"]), max_iter=max_iter, tol=tol)

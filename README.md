# ARBITER-MS

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg)](https://pytorch.org/)
[![Paper](https://img.shields.io/badge/Paper-PDF-B31B1B.svg)](paper/ARBITER-MS.pdf)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Asimo%2FARBITER--MS-FFD21E.svg)](https://huggingface.co/Asimo/ARBITER-MS)

**Paper:** [`ARBITER-MS.pdf`](paper/ARBITER-MS.pdf) · **Model Weights:** [`Asimo/ARBITER-MS`](https://huggingface.co/Asimo/ARBITER-MS) · **Companion Simulator:** [`DrHB/PathDAG`](https://github.com/DrHB/PathDAG) ([paper](https://github.com/DrHB/PathDAG/blob/main/paper/PathDAG.pdf), [weights](https://huggingface.co/Asimo/PathDAG)) · **CASMI 2026 Solution:** [8th Place (Solo Gold)](https://github.com/DrHB/casmi26-8th-place-solution)

ARBITER-MS (*Arbitrated Retrieval and Open-Set Identification for Mass Spectrometry*) ranks candidate 2D molecular structures from tandem mass spectra (LC-MS/MS) and estimates whether the true structure is absent from the candidate shortlist. It combines multi-prefix spectrum-molecule embeddings (`MatryoMS`), candidate-relative cleavage scoring across `[5, 12, 25] ppm` tolerances (`SubFormDuel`), five-energy fragmentation simulation (`PathDAG + IsoCL` with `CEMix` reranking), and a Peak x Candidate set arbitrator (`SpecSet`) that compares measured peaks against predicted-but-unobserved ions alongside a `NONE_OF_ABOVE` rejection token.

Architecture details, split-isolation provenance, and scope boundaries are documented in [`MODEL_CARD.md`](MODEL_CARD.md).

## Installation

```bash
git clone https://github.com/DrHB/PathDAG.git && pip install -e ./PathDAG
git clone https://github.com/DrHB/ARBITER-MS.git
cd ARBITER-MS
pip install -e .
```

## Quickstart

Python API (downloads public pretrained weights automatically from Hugging Face):

```python
from arbiter_ms import ARBITERPipeline

pipe = ARBITERPipeline.from_pretrained("Asimo/ARBITER-MS", track="mass", pathdag_repo="Asimo/PathDAG")
out = pipe.rank(
    peaks=[(116.05, 1.0), (89.04, 0.166), (203.03, 0.031)],
    precursor_mz=320.0852,
    candidate_smiles=[
        "O=C(Nc1ccc(-c2nccs2)cc1)c1cc2ccccc2[nH]1",
        "O=C(Cc1nc(-c2ccccn2)cs1)c1ccc2c(c1)N=CC2",
    ],
    ce=60.0,
    adduct="[M+H]+",
    instrument="Orbitrap",
)
print(out["p_absent"], out["p_absent_platt"], out["candidates"][0])
```

Unlabeled cohort prevalence adaptation is available via `pipe.apply_saerens_em([out, ...])`. Command line:

```bash
arbiter-rank --track mass --precursor-mz 320.0852 --ce 60 --adduct "[M+H]+" --instrument Orbitrap --peaks "116.05:1.0,89.04:0.166,203.03:0.031" --candidates "O=C(Nc1ccc(-c2nccs2)cc1)c1cc2ccccc2[nH]1" "O=C(Cc1nc(-c2ccccn2)cs1)c1ccc2c(c1)N=CC2"
```

## MassSpecGym v1.5 Comparison (`MCES >= 10`, `n = 17,556`, `|C| <= 256`)

Closed-set retrieval on full MassSpecGym v1.5 test pools (evaluated stages select up to 48 candidates using `512-d` `MatryoMS-GINE` scores and simulate up to 16 candidates with identical `PathDAG + IsoCL v2` predictions; standalone `32-d` `MatryoMS-GINE` reaches `15.58%` Mass Hit@1 and `64.97%` Hit@20, corresponding to `5.83 GB` calculated fp16 vector-matrix storage for `91.05M` structures versus `93.24 GB` at `512-d`):

| Method | Mass Hit@1 [99.9% CI] | Mass Hit@5 | Mass MCES@1 | Formula Hit@1 [99.9% CI] | Formula Hit@5 | Formula MCES@1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `JESTR` (author-reported) | 15.13% | 36.75% | -- | 11.85% | 32.95% | -- |
| `MSAlign` | 16.24% | -- | -- | -- | -- | -- |
| `MIST 4M-aug + MIST-CF` (train-only CF: `50.5%` acc.) | 32.14% | -- | -- | **40.31%** | **58.87%** | -- |
| `ICEBERG 2.0 w/ CF` (imputed CE) | -- | -- | -- | 36.18% | -- | -- |
| `GLACIER w/ CF` (imputed CE) | -- | -- | -- | 39.47% | -- | -- |
| **Embedding retrieval** (`MatryoMS-GINE`, `d = 512`) | 15.52% [14.65, 16.47] | 37.59% | 17.06 | 12.17% [11.38, 13.01] | 29.45% | 11.18 |
| **`+ cleavage scoring`** (`SubFormDuel`, Top-48) | 34.11% [32.88, 35.32] | 55.72% | 13.17 | 22.90% [21.82, 23.88] | 44.81% | 8.86 |
| **`+ simulated spectra`** (`PathDAG + IsoCL`, Top-16) | 44.63% [43.32, 45.79] | 61.55% | 11.00 | 31.44% [30.30, 32.59] | 51.77% | 7.27 |
| **`+ SpecSet` (`ARBITER-MS`, Top-16)** | **49.28%** [48.05, 50.47] | **63.46%** | **9.30** | 35.76% [34.59, 36.96] | 53.95% | **6.15** |

Pre-ranking connectivity-grouped open-set detection (`1,498` withheld vs. `1,499` present `InChIKey[:14]` groups removed prior to Stage-1 retrieval; `0` shared connectivity keys; `EM MAE` is true per-cohort prior MAE across `6 x 30 = 180` unlabeled test cohorts over a frozen development-set Platt calibrator):

| Top-16 Arbitrator | Capacity | Forced Mass / Form. Hit@1 | Mass AUROC (`Tan >= 0.70` / Truth-Only) | Mass FPR@95 | Mass EM MAE | Formula AUROC (`Tan >= 0.70` / Truth-Only) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pointwise equal z-average | Fixed rule | 43.38% / 31.46% | 0.6135 / 0.5954 | 89.40% | 0.2990 | 0.5625 / 0.5382 |
| Score-margin SVM (RBF) | 4,739 / 5,164 SVs | 43.38% / 31.46% | 0.6463 / 0.6283 | 88.94% | 0.2950 | 0.5907 / 0.5570 |
| Pointwise MLP | 19.1K | 47.78% / 34.82% | 0.6800 / 0.6596 | 79.11% | 0.0468 | **0.6003** / 0.5692 |
| 1D Candidate Set Transformer | 405K | 47.19% / 34.69% | 0.6716 / 0.6540 | 78.46% | 0.0575 | 0.5857 / 0.5641 |
| **`2D SpecSet` (observed peaks only)** | 747K | 48.85% / **35.79%** | 0.7050 / 0.6815 | 74.99% | 0.0487 | 0.5976 / **0.5754** |
| **`2D SpecSet` (`+ unobserved peaks`)** | 747K | **49.28%** / 35.76% | **0.7133** (`+0.0084`) / **0.6919** (`+0.0104`) | **73.91%** | **0.0281** | 0.5824 (`-0.0153`) / 0.5556 (`-0.0198`) |

## Training and Verification Scripts

- `scripts/rank.py` (`arbiter-rank` CLI) scores query spectra (`--peaks` or `--peaks-json`) against candidate SMILES (`--candidates` or `--candidates-file`) and writes JSON output (`--output`).
- `python scripts/train_specset_openset.py --smoke-test` runs a deterministic CPU smoke test verifying H-shift gating, masked complete/short/empty shortlists, `eval()` repeatability (`diff = 0.0`), and permutation equivariance.
- `scripts/train_ssl_gems_safe.py`, `scripts/train_matryoms.py`, and `scripts/train_specset_openset.py` reproduce spectral overlap filtering + masked-peak pretraining, six-prefix `MatryoMS` training, and `SpecSet` open-set training/calibration (`pip install -e ".[train,eval]"`).

## Citation

```bibtex
@unpublished{arbiterms2026,
  author = {Bukhari, Habib},
  title  = {{ARBITER-MS: Molecular Retrieval and Open-Set Detection from Tandem Mass Spectra}},
  year   = {2026},
  note   = {Manuscript},
  url    = {https://github.com/DrHB/ARBITER-MS}
}
```

## Acronyms & Terminology

| Acronym | Meaning |
| :--- | :--- |
| **ARBITER-MS** | Arbitrated Retrieval and Open-Set Identification for Mass Spectrometry |
| **LC-MS/MS** | Liquid Chromatography–Tandem Mass Spectrometry |
| **MatryoMS-GINE** | Matryoshka Mass-Spectrometry Dual Encoder with Graph Isomorphism Network with Edge features (`GINE`) |
| **SubFormDuel** | Subformula-Tree Dueling Axial Transformer for multi-tolerance bond-cleavage scoring |
| **PathDAG** | Directed Acyclic Graph neural fragmentation simulator (companion model) |
| **IsoCL** | Isomer-Contrastive Learning |
| **CEMix** | Collision-Energy Mixture reranking across five collision energies (`12, 24, 38, 55, 75 eV`) |
| **SpecSet** | Spectral Set Arbitrator (2D Peak × Candidate + Set Transformer ranking and rejection model) |
| **MCES@1** | Mean Maximum Common Edge Subgraph distance of the rank-1 prediction to the reference |
| **AUROC / AP** | Area Under the Receiver Operating Characteristic curve / Average Precision |
| **FPR@95** | False Positive Rate at 95% withheld-reference recall |
| **AURC** | Area Under the Risk–Coverage curve |
| **Saerens EM** | Expectation–Maximization prior-shift adaptation for unlabeled cohorts |

## License

Code and released model weights are licensed under **Apache-2.0** (see [`LICENSE`](LICENSE)). Upstream datasets (`MassSpecGym v1.5`, `GeMS-A10`, `CASMI 2022`, and reference chemical libraries) remain subject to their respective open community licenses.

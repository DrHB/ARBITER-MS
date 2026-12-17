# ARBITER-MS Model Card

## Model Details

- **Model family**: `ARBITER-MS` (`MatryoMS-GINE`, `SubFormDuel`, `SpecSet` Mass and Formula arbitrators, paired with companion [`PathDAG v2 + IsoCL`](https://huggingface.co/Asimo/PathDAG))
- **Tasks**: Candidate molecular structure retrieval from tandem mass spectra (LC-MS/MS) and open-set missing-reference detection
- **Parameters**: `40,708,875` (`MatryoMS-GINE`), `206,669` (`SubFormDuel`), `747,253` (`SpecSet` per track), plus `33,466,386` in companion `PathDAG v2 + IsoCL`
- **Code repository**: [`https://github.com/DrHB/ARBITER-MS`](https://github.com/DrHB/ARBITER-MS)
- **Manuscript (PDF)**: [`paper/ARBITER-MS.pdf`](https://github.com/DrHB/ARBITER-MS/blob/main/paper/ARBITER-MS.pdf)
- **Pretrained weights**: [`https://huggingface.co/Asimo/ARBITER-MS`](https://huggingface.co/Asimo/ARBITER-MS) (companion simulator: [`https://huggingface.co/Asimo/PathDAG`](https://huggingface.co/Asimo/PathDAG))
- **License**: Apache-2.0 (code and released weights; upstream datasets remain under their respective open licenses)

### Architecture Summary

1. **`MatryoMS-GINE` (`40.71M` parameters)**: Couples a 6-layer GeGLU continuous dual-scale Fourier `m/z` and neutral-loss Transformer (`d = 512`, 8 heads, initialized from masked-peak self-supervision) to a fused 4-layer `GINE` graph encoder and 4,282-feature count-fingerprint MLP. Supervised simultaneously across six nested coordinate prefixes `d in {16, 32, 64, 128, 256, 512}` with mass-block/same-formula hard negatives (`0.40` weight after 400-step linear ramp) and microlocal Morgan Tanimoto correlation alignment (`0.25` weight; inverse-temperature clamp `[1, 100]`).
2. **`SubFormDuel` (`206,669` parameters)**: Enumerates up to 39 connected depth-2 cleavage subgraphs (`<= 4` broken bonds) and 9 neutral losses per shortlisted candidate, evaluating Gaussian mass-match kernels against up to 40 neutral-shifted query peaks across `[5, 12, 25] ppm` tolerances (`2, 5, 12 mDa` floors) and `+-1H / +-2H` shifts through 3 alternating Peak-Axis and Candidate-Axis Transformer blocks (`d = 64`, 4 heads). Standardized `MatryoMS` (`0.55`) and `SubFormDuel` (`0.45`) scores select up to 16 candidates.
3. **Five-energy `PathDAG + IsoCL` simulation and `CEMix`**: Simulates up to 16 shortlisted structures across `{12, 24, 38, 55, 75} eV` (`<= 96` predicted peaks retained per energy) using companion [`Asimo/PathDAG`](https://huggingface.co/Asimo/PathDAG) (`v2-isocl`). `CEMix` combines spectral entropy similarity (`0.70`) with `+-2H`-shifted `0.01 Da` binned overlap (`0.30`), weighting energies by an inverse-temperature `12` softmax over the top eight candidates per energy; candidate-specific peak alignment before `SpecSet` matrix assembly uses an inverse-temperature `8` softmax over cosine-like peak overlaps.
4. **`SpecSet` (`747,253` parameters per track)**: Receives standardized intrinsic candidate features `C in R^{K x 16}` (global validation z-score, valid-list z-score, gap to valid-list maximum, and tie-averaged valid-list rank percentile across `32-d` `MatryoMS`, `512-d` `MatryoMS`, `SubFormDuel`, and `CEMix`) and a `(K x 68 x 8)` Peak x Candidate evidence matrix covering up to 44 observed peaks (checking both insertion neighbors and gating `+1H` / `-1H` independently) and up to 24 shared predicted-but-unobserved peak positions (`>= 0.01` normalized probability, `> 0.03 Da` from observed peaks, `0.015` indicator flag). Explicit candidate-validity masks `v_k in {0, 1}` exclude padded slots across axial attention, centering, reductions, and softmax normalization with a learnable `NONE_OF_ABOVE` rejection token (`p_absent = 1` on empty lists). Probabilities are calibrated on a frozen development partition (1D Platt scaling) and optionally adapted to unlabeled target cohorts via Saerens expectation-maximization (`Saerens EM`).

## Intended Use and Limitations

### Intended Use

- Ranking candidate 2D small-molecule structures (`|C| <= 256` or pre-retrieved mass/formula pools) against positive-mode electrospray LC-MS/MS spectra (`[M+H]+` and `[M+Na]+`, Orbitrap and QTOF, including scans with missing collision-energy or analyzer headers).
- Estimating shortlist-absence and missing-reference scores in precursor-mass candidate searches, and adapting rejection posteriors across unlabeled cohorts under missing-reference prevalence shifts.

### Scope Boundaries and Known Limitations

- **Precursor-mass versus same-formula open-set regime**: Adding predicted-but-unobserved peaks improves spectrum-weighted missing-reference detection on MassSpecGym v1.5 precursor-mass pools under both truth-plus-analog removal (`0.7050 -> 0.7133`, `+0.0084`, molecule-clustered 95% CI `[+0.0013, +0.0156]`) and truth-only removal (`0.6815 -> 0.6919`, `+0.0104`, `[+0.0030, +0.0178]`), while structure-balanced molecule means show near-zero delta (`-0.0012`). Under known-formula constraints, unobserved-peak features confer no detection gain (`0.5976 -> 0.5824`, `-0.0153`; `0.5754 -> 0.5556` truth-only), and full-pool formula predictors (`MIST 4M-aug` `40.31%`, imputed-CE `GLACIER` `39.47%`, `ICEBERG 2.0` `36.18%`) exceed the Top-48/Top-16 shortlist funnel (`35.76%`).
- **False rejections from simulator overprediction**: Predicted ions can be absent from a measured scan because the forward simulator overestimates an intensity—particularly on sodiated `[M+Na]+` or missing-energy spectra (for example `MassSpecGymID0249744`, where overpredicted `m/z 149.02/149.05` ions shift `p_absent` on a rank-1 reference from `0.309` to `0.768`)—or because low-abundance ions fall below experimental detection limits.
- **External cross-cohort rejection (`CASMI 2022`)**: In deterministic `eval()` retrospective evaluation on 146 MassSpecGym-`train`-disjoint positive-mode CASMI 2022 Orbitrap queries (127 in-pool, 19 absent from the supplied PubChem pool; 140 disjoint from `train U val`), closed-pool ranking transferred (`24/146 = 16.44%` observed-only and `19/146 = 13.01%` full `SpecSet` on `|C| <= 256`; `21/146 = 14.38%` and `18/146 = 12.33%` on uncapped pools of median 1,289 candidates), whereas pool-absence AUROCs (`0.5064 [0.3580, 0.6547]` capped; `0.6092 [0.4542, 0.7544]` uncapped) had 95% CIs spanning chance. Monotonic Platt or Saerens EM recalibration preserves rank order and cannot resolve cross-cohort score overlap.
- **Evaluated `512-d` shortlist path versus `32-d` storage projection**: All downstream accuracy benchmarks select Top-48 shortlists from supplied pools using `512-d` `MatryoMS-GINE` scores. Compact `32-d` vector storage (`5.83 GB fp16` / `2.91 GB int8` for `91,050,830` vectors) is theoretical vector-matrix arithmetic (`int8` accuracy was not evaluated), and component GPU timings (`0.077 ms` spectral encode, `0.39 / 2.24 ms` projected `91.05M` fp16 matmul, `1.068 ms` extrapolated Top-48 `SubFormDuel`, `86.544 ms` batched Top-16 five-energy `PathDAG + IsoCL`, `0.158 ms` `SpecSet`) exclude mass-window indexing, host-to-GPU vector fetching, and RDKit graph construction.
- **Analytical and training scope**: Validated only on positive-mode electrospray (`[M+H]+`, `[M+Na]+`), depth-2 connected cleavage subgraphs plus 9 neutral losses in `SubFormDuel`, and single-seed training checkpoints.

## Split-Use and Data Provenance

- **Supervised base split**: MassSpecGym v1.5 (`train`: `194,119` spectra / `22,742` planar `InChIKey[:14]`; `val`: `19,429 / 3,184`; `test`: `17,556 / 2,997`; `MCES >= 10` cross-split separation; zero connectivity or tautomer overlap; zero commercial NIST spectra, third-party foundation-model weights, or bibliometric/pool-cardinality features). Among `17,556` test queries, `9,954` belong to `simulation_challenge` and `7,602` (`43.3%`) are non-simulation queries (`7,394` missing CE, `409` missing analyzer, `406` missing both = `7,397` incomplete-metadata scans plus `205` complete-metadata `[M+Na]+` scans).
- **Filtered unlabeled spectral pretraining**: `75% / 25%` mixture of `2,987,570` filtered GeMS-A10 positive-mode scans (removing `12,430` of `3,000,000` unannotated scans within `10 ppm` precursor `m/z` and `0.02 Da` binned cosine `>= 0.85` of any `val U test` scan; molecular disjointness of unannotated GeMS scans remains unverified) and unlabeled MassSpecGym-`train` scans (`15,000` steps, batch size `512`).
- **Filtered auxiliary decoy structures**: `2,782,082` structures (`2,039,399` flagged as same-formula training isomers) after excluding `3,247` connectivity/tautomer matches and `53,533` compounds with 2,048- or 4,096-bit radius-2 Morgan Tanimoto `>= 0.70` to any of the `6,181` `val U test` connectivity keys (max retained `0.6991`).
- **Disjoint validation partitions for arbitration and calibration**: `5,000` validation spectra (`1,967` `InChIKey[:14]`) partitioned with `0` shared connectivity keys across any pair into `val_train` (`2,988` spectra / `1,180` keys for `SpecSet` and SVM fitting), `val_select` (`1,066` spectra / `393` keys for checkpoint selection), and `val_calib` (`946` spectra / `394` keys frozen for 1D Platt scaling; zero test labels accessed).
- **Compute**: Trained and timed on `1x NVIDIA RTX A6000` (`48 GB`).

## Evaluation Summary

### 1. Closed-Set Retrieval and Stratification (`MassSpecGym v1.5`, `n = 17,556`, `|C| <= 256`)

- **Cutoff recall (`512-d` `MatryoMS-GINE` -> `SubFormDuel`)**: Top-48 / Top-16 recall is `80.88% / 70.22%` on Mass (`0` lists `< 16`) and `75.34% / 63.20%` on Formula (`1,564` lists `< 16`, `0` empty). Paired `32-d` vs. `512-d` Top-48 recall is `81.43%` vs. `80.88%` on Mass and `75.47%` vs. `75.34%` on Formula.
- **Matched Stage-3 vs. Stage-4 (`PathDAG + IsoCL v2` identical Top-16 shortlists)**:
  - **Mass**: Fixed Stage-3 `44.63%` (`MCES@1 11.00`, `4` `100`-point solver fallbacks) -> Observed-only `SpecSet` `48.85%` (`MCES@1 9.45`, `3` fallbacks) -> Full `SpecSet` **`49.28%`** (query 99.9% CI `[48.05, 50.47]`, molecule-clustered 95% CI `[45.65, 52.94]`, structure-balanced `66.71%`, conditional Top-16 survivor Hit@1 `70.18%`, `63.86%` on `9,954` simulation queries, `30.19%` on `7,602` non-simulation queries, `MCES@1 9.30` with `0` fallbacks; paired `+4.65 pp` over Stage-3, clustered 95% CI `[+3.73, +5.60]`).
  - **Formula**: Fixed Stage-3 `31.44%` (`MCES@1 7.27`) -> Observed-only `SpecSet` **`35.79%`** (`MCES@1 6.24`) -> Full `SpecSet` `35.76%` (query 99.9% CI `[34.59, 36.96]`, clustered 95% CI `[32.87, 38.73]`, structure-balanced `48.19%`, conditional Top-16 `56.58%`, `42.80%` simulation / `26.55%` non-simulation, `MCES@1 6.15`, `0` fallbacks; paired `+4.32 pp` over Stage-3, `[+3.11, +5.53]`).

### 2. Pre-Ranking Connectivity-Grouped Open-Set, Controls, and Prior Shift (`n = 17,556`)

- **Mass (`1,498` withheld / `1,499` present `ik14` = `8,860 / 8,696` spectra, `0` shared `ik14`)**: Full `SpecSet` reaches `0.7133` withheld-reference AUROC (`0.7035` AP, `73.91%` FPR@95 / `26.09%` present retained, `0.3325` withheld AURC, `0.5077` all-error AURC, `0.8173` shortlist-absence AUROC) under truth-plus-analog removal (`Tan >= 0.70`), gaining `+0.0084` over observed-only `0.7050` (query 95% CI `[+0.0053, +0.0114]`, clustered 95% CI `[+0.0013, +0.0156]`), and `0.6919` vs. `0.6815` (`+0.0104`, clustered 95% CI `[+0.0030, +0.0178]`) under truth-only removal. At frozen dev-set thresholds, the `95%` withheld-recall point yields `12.8` correct vs. `4.0` wrong accepted IDs per 100 queries (`76.3%` precision), and the `50%`-coverage point yields `21.9` correct vs. `29.8` wrong per 100.
- **Formula (`1,749` lists `< 16`, `39` empty under truth+analog)**: Observed-only `0.5976` vs. full `0.5824` (`-0.0153`, clustered 95% CI `[-0.0375, +0.0053]`; `0.5754` vs. `0.5556` truth-only).
- **Shortcut and equivariance controls**: Sham-removal AUROC is `0.4885` (Mass full) and `0.4891` (Formula full); slot-padding diagnostic OOF AUROC is `0.4416` (Mass) and `0.4590` (Formula); test-time random candidate permutations across 500 shortlists give median logit difference `2e-7`.
- **Frozen dev-set Platt + unlabeled Saerens EM (`6` priors `0.05..0.55` x `30` cohorts of `2,000` queries)**: True per-cohort MAE is `0.0281` (pooled RMSE `0.0339`) for full Mass `SpecSet` vs. `0.0487` observed-only and `0.2950` score-margin SVM; at `5%` prevalence, Brier score drops from `0.2201` (Platt, before EM) to `0.0497` (post-EM; prevalence-only oracle `0.0475`).

## Checkpoints and SHA-256 Digests

Hosted at [`https://huggingface.co/Asimo/ARBITER-MS`](https://huggingface.co/Asimo/ARBITER-MS) (companion `pathdag_v2_isocl.pt` is loaded directly from [`https://huggingface.co/Asimo/PathDAG`](https://huggingface.co/Asimo/PathDAG)):

| Module | Filename | Parameters | Size (bytes) | SHA-256 |
| :--- | :--- | ---: | ---: | :--- |
| `MatryoMS-GINE` (`step 7,000` val best) | `matryoms_v2.pt` | `40,708,875` | `162,892,223` | `b4cba87da8d78ce0d65d610ca571b075561bfc0fa47e899d194548e8a75755ac` |
| `SubFormDuel` (SWA checkpoint) | `subformduel.pt` | `206,669` | `852,237` | `c9c40c5920a145b2c868aeee9402e5c6db8ca12420b2ac70625668a42010d0b9` |
| `SpecSet` (Mass track + norm/Platt) | `specset_mass.pt` | `747,253` | `3,031,218` | `fcdcff5447947b13b1fb1f8691cd5d51836a22e93c061f672a82b1ecbaa0e211` |
| `SpecSet` (Formula track + norm/Platt) | `specset_formula.pt` | `747,253` | `3,031,641` | `0cf33850cb5d8b0c00b944369ffaad364f7f292e6aca9905a503d31d634c98cc` |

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

## License

Apache-2.0 for code and released model weights (see [`LICENSE`](LICENSE)). Upstream datasets (`MassSpecGym v1.5`, `GeMS-A10`, and `CASMI 2022`) remain governed by their respective open licenses.

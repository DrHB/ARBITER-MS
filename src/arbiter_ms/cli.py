"""Command-line interface (`arbiter-rank`) for ARBITER-MS candidate ranking and open-set detection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .pipeline import ARBITERPipeline, DEFAULT_HF_REPO_ID, DEFAULT_PATHDAG_REPO_ID, DEFAULT_PATHDAG_VARIANT


def _parse_peaks_arg(peaks_str: str | None, peaks_json: Path | None) -> list[tuple[float, float]]:
    if peaks_json is not None:
        raw = json.loads(peaks_json.read_text())
        if isinstance(raw, dict) and "mz" in raw and "intensity" in raw:
            return [(float(m), float(i)) for m, i in zip(raw["mz"], raw["intensity"])]
        if isinstance(raw, list) and raw and isinstance(raw[0], dict):
            return [(float(p["mz"]), float(p.get("rel_intensity", p.get("intensity", 0.0)))) for p in raw]
        return [(float(m), float(i)) for m, i in raw]
    if not peaks_str:
        raise ValueError("Provide either --peaks 'mz1:int1,mz2:int2,...' or --peaks-json FILE")
    out: list[tuple[float, float]] = []
    for tok in peaks_str.split(","):
        tok = tok.strip()
        if not tok:
            continue
        m_s, i_s = tok.split(":")
        out.append((float(m_s), float(i_s)))
    return out


def _parse_candidates_arg(cands: list[str] | None, cands_file: Path | None) -> list[str]:
    out: list[str] = []
    if cands:
        out.extend(c.strip() for c in cands if c.strip())
    if cands_file is not None:
        out.extend(line.strip() for line in cands_file.read_text().splitlines() if line.strip())
    if not out:
        raise ValueError("Provide candidate SMILES via --candidates or --candidates-file")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="arbiter-rank",
        description="Rank molecular candidates and estimate open-set reference absence from an MS/MS spectrum.",
    )
    ap.add_argument("--peaks", type=str, default=None, help="Comma-separated mz:intensity pairs (e.g. '105.03:1.0,149.02:0.45')")
    ap.add_argument("--peaks-json", type=Path, default=None, help="JSON file containing [[mz, int], ...] or {'mz': [...], 'intensity': [...]}")
    ap.add_argument("--precursor-mz", type=float, required=True, help="Precursor ion m/z")
    ap.add_argument("--candidates", nargs="*", default=None, help="Candidate SMILES strings")
    ap.add_argument("--candidates-file", type=Path, default=None, help="Newline-delimited file of candidate SMILES")
    ap.add_argument("--track", choices=("mass", "formula"), default="mass", help="SpecSet track checkpoint ('mass' or 'formula')")
    ap.add_argument("--ce", type=float, default=None, help="Optional collision energy in eV (omit if unknown)")
    ap.add_argument("--adduct", type=str, default="[M+H]+", choices=("[M+H]+", "[M+Na]+"))
    ap.add_argument("--instrument", type=str, default="Orbitrap")
    ap.add_argument("--repo-id", type=str, default=DEFAULT_HF_REPO_ID, help="HuggingFace repo for ARBITER-MS weights")
    ap.add_argument("--pathdag-repo", type=str, default=DEFAULT_PATHDAG_REPO_ID, help="HuggingFace repo for companion PathDAG simulator")
    ap.add_argument("--pathdag-variant", type=str, default=DEFAULT_PATHDAG_VARIANT, choices=("v2", "v2-isocl"))
    ap.add_argument("--device", type=str, default=None, help="Device ('cuda', 'cpu', or 'auto')")
    ap.add_argument("--top-n", type=int, default=16, help="Maximum ranked candidates to print")
    ap.add_argument("--output", type=Path, default=None, help="Optional JSON path to save full output")
    args = ap.parse_args(argv)

    peaks = _parse_peaks_arg(args.peaks, args.peaks_json)
    cands = _parse_candidates_arg(args.candidates, args.candidates_file)
    pipe = ARBITERPipeline.from_pretrained(
        repo_id=args.repo_id,
        track=args.track,
        pathdag_repo=args.pathdag_repo,
        pathdag_variant=args.pathdag_variant,
        device=args.device,
    )
    res: dict[str, Any] = pipe.rank(
        peaks=peaks,
        precursor_mz=args.precursor_mz,
        candidate_smiles=cands,
        ce=args.ce,
        adduct=args.adduct,
        instrument=args.instrument,
        return_diagnostics=True,
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(res, indent=2) + "\n")
    summary = {**res, "candidates": res["candidates"][: args.top_n]}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

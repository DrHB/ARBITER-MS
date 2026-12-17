"""ARBITER-MS: Molecular Retrieval and Open-Set Detection from Tandem Mass Spectra."""
from .scratch_encoder import MassHeadTree, ScratchEncoder
from .specset import (
    PointwiseMLP,
    Set1DTransformer,
    SpecSetScratch,
    apply_platt_calibrator,
    apply_saerens_em,
    augment_bag_features,
    build_ce_aligned_pred_spectrum,
    build_peak_cand_matrix,
    predict_logits_eval,
    prospective_platt_em_sweep,
    saerens_em_adapt,
)
from .subformduel import SubFormDuel, extract_cleavage_subgraphs

try:
    from .matryoms import (
        PREFIXES,
        GINECountMolTower,
        GINEGraphEncoder,
        MatryoMSv2,
        build_csr_graphs_parallel,
        microlocal_geometry_loss,
        slice_csr_batch,
    )
    from .pipeline import (
        ARBITERPipeline,
        DEFAULT_HF_REPO_ID,
        DEFAULT_PATHDAG_REPO_ID,
        DEFAULT_PATHDAG_VARIANT,
    )
except ImportError:  # rdkit optional for SpecSet-only smoke tests
    PREFIXES = (16, 32, 64, 128, 256, 512)
    DEFAULT_HF_REPO_ID = "Asimo/ARBITER-MS"
    DEFAULT_PATHDAG_REPO_ID = "Asimo/PathDAG"
    DEFAULT_PATHDAG_VARIANT = "v2-isocl"
    ARBITERPipeline = None

__all__ = [
    "ARBITERPipeline",
    "DEFAULT_HF_REPO_ID",
    "DEFAULT_PATHDAG_REPO_ID",
    "DEFAULT_PATHDAG_VARIANT",
    "PREFIXES",
    "ScratchEncoder",
    "MassHeadTree",
    "GINEGraphEncoder",
    "GINECountMolTower",
    "MatryoMSv2",
    "microlocal_geometry_loss",
    "build_csr_graphs_parallel",
    "slice_csr_batch",
    "SubFormDuel",
    "extract_cleavage_subgraphs",
    "PointwiseMLP",
    "Set1DTransformer",
    "SpecSetScratch",
    "augment_bag_features",
    "build_ce_aligned_pred_spectrum",
    "build_peak_cand_matrix",
    "predict_logits_eval",
    "apply_platt_calibrator",
    "apply_saerens_em",
    "saerens_em_adapt",
    "prospective_platt_em_sweep",
]

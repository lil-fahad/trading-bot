"""Research-only, leakage-aware multi-model training for US daily equities."""

from .panel import FEATURE_NAMES, PanelSample, build_symbol_samples, feature_vector
from .splits import ChronologicalSplit, chronological_split
from .ensemble import fit_research_ensemble, inverse_error_weights, predict_from_bundle

__all__ = [
    "FEATURE_NAMES", "PanelSample", "build_symbol_samples", "feature_vector",
    "ChronologicalSplit", "chronological_split", "fit_research_ensemble",
    "inverse_error_weights", "predict_from_bundle",
]

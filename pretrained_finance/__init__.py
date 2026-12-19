"""Finance-native pretrained forecasting research tools.
Importing this package never downloads weights, imports torch, or places orders.
"""
from .registry import MODEL_REGISTRY, ModelSpec, get_model, list_models
from .data import prices_to_simple_returns, prices_to_excess_returns, compound_returns
from .evaluation import evaluate_walk_forward

__all__ = ["MODEL_REGISTRY", "ModelSpec", "get_model", "list_models",
           "prices_to_simple_returns", "prices_to_excess_returns", "compound_returns", "evaluate_walk_forward"]

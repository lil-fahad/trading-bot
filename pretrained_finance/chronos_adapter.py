"""Lazy Chronos adapters for finance-native returns and Chronos-3 challengers."""
from __future__ import annotations
from pathlib import Path
from collections.abc import Callable
import json
import os
import tempfile
from .registry import get_model

class FinanceModelError(RuntimeError):
    pass

def resolve_revision(repo_id: str, *, cache_dir: str | Path, local_files_only: bool = False) -> str:
    """Resolve a Hub branch to a full immutable commit SHA and persist it locally."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    lock_path = cache / "finance-model-lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.exists() else {}
    if repo_id in lock:
        revision = lock[repo_id]
        if not isinstance(revision, str) or len(revision) != 40:
            raise FinanceModelError(f"Invalid locked revision for {repo_id}.")
        return revision
    if local_files_only:
        raise FinanceModelError(f"No immutable revision is locked for {repo_id}; resolve it online first.")
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise FinanceModelError("Install requirements-finance-models.txt to resolve model revisions.") from exc
    revision = HfApi().model_info(repo_id).sha
    if not isinstance(revision, str) or len(revision) != 40:
        raise FinanceModelError(f"Hugging Face did not return a full commit SHA for {repo_id}.")
    lock[repo_id] = revision
    fd, temporary = tempfile.mkstemp(prefix="finance-model-lock-", dir=cache)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(lock, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, lock_path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return revision

class ChronosReturnPredictor:
    """Forecast daily simple returns; never accepts or transforms raw price levels."""
    def __init__(self, model_key: str, *, cache_dir: str | Path = "models/pretrained/finance",
                 device: str = "cpu", local_files_only: bool = True, pipeline=None):
        self.spec = get_model(model_key)
        if self.spec.adapter_status != "implemented":
            raise FinanceModelError(f"{model_key} does not have a validated runtime adapter.")
        if self.spec.family not in {"chronos", "chronos3"}:
            raise FinanceModelError(f"{model_key} is not a Chronos-family model.")
        self.cache_dir = Path(cache_dir)
        self.device = device
        self.local_files_only = local_files_only
        self._pipeline = pipeline
        self._revision = None

    @property
    def revision(self):
        if self._revision is None:
            self._revision = resolve_revision(
                self.spec.repo_id, cache_dir=self.cache_dir, local_files_only=self.local_files_only
            )
        return self._revision

    def _load(self):
        try:
            from chronos import ChronosPipeline, BaseChronosPipeline
        except ImportError as exc:
            raise FinanceModelError("Install requirements-finance-models.txt for Chronos inference.") from exc
        kwargs = {
            "revision": self.revision, "device_map": self.device,
            "cache_dir": str(self.cache_dir), "local_files_only": self.local_files_only,
        }
        pipeline_cls = BaseChronosPipeline if self.spec.family == "chronos3" else ChronosPipeline
        self._pipeline = pipeline_cls.from_pretrained(self.spec.repo_id, **kwargs)
        return self._pipeline

    def predict_many(
        self, contexts: list[list[float]], horizon: int, *, batch_size: int = 16,
        num_samples: int = 100,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[list[float]]:
        """Forecast equal-length return contexts in batches to reduce inference overhead."""
        import math

        if not contexts or type(horizon) is not int or horizon < 1:
            raise ValueError("Non-empty return contexts and a positive integer horizon are required.")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        if type(num_samples) is not int or num_samples < 1:
            raise ValueError("num_samples must be a positive integer.")
        normalized = [[float(value) for value in context] for context in contexts]
        if any(not context for context in normalized):
            raise ValueError("Every return context must be non-empty.")
        if len({len(context) for context in normalized}) != 1:
            raise ValueError("Batched return contexts must have equal lengths.")
        if any(not math.isfinite(value) or value <= -1.0 for context in normalized for value in context):
            raise ValueError("Return contexts must contain finite simple returns greater than -100%.")
        pipeline = self._pipeline or self._load()
        try:
            import torch
        except ImportError as exc:
            raise FinanceModelError("PyTorch is required for Chronos inference.") from exc
        output: list[list[float]] = []
        for offset in range(0, len(normalized), batch_size):
            batch = torch.tensor(normalized[offset:offset + batch_size], dtype=torch.float32)
            samples = pipeline.predict(batch, prediction_length=horizon, num_samples=num_samples)
            if getattr(samples, "ndim", None) == 3:
                medians = samples.median(dim=1).values
            elif getattr(samples, "ndim", None) == 2 and len(batch) == 1:
                medians = samples.median(dim=0).values.unsqueeze(0)
            else:
                raise FinanceModelError("Chronos returned an unexpected batched sample tensor shape.")
            rows = medians.detach().cpu().tolist()
            if len(rows) != len(batch) or any(len(row) != horizon for row in rows):
                raise FinanceModelError("Chronos returned a short or malformed batched forecast.")
            if any(not math.isfinite(float(value)) or float(value) <= -1.0 for row in rows for value in row):
                raise FinanceModelError("Chronos returned invalid simple-return predictions.")
            output.extend([[float(value) for value in row] for row in rows])
            if progress_callback is not None:
                progress_callback(len(output), len(normalized))
        return output

    def __call__(self, context_returns: list[float], horizon: int) -> list[float]:
        return self.predict_many([context_returns], horizon)[0]

"""Lazy Chronos adapters for finance-native returns and Chronos-3 challengers."""
from __future__ import annotations
from pathlib import Path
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
            handle.write("\\n")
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

    def __call__(self, context_returns: list[float], horizon: int) -> list[float]:
        if not context_returns or type(horizon) is not int or horizon < 1:
            raise ValueError("A non-empty return context and positive integer horizon are required.")
        if any(not isinstance(value, (int, float)) for value in context_returns):
            raise ValueError("Return context must be numeric.")
        pipeline = self._pipeline or self._load()
        try:
            import torch
            context = torch.tensor(context_returns, dtype=torch.float32)
        except ImportError as exc:
            raise FinanceModelError("PyTorch is required for Chronos inference.") from exc
        samples = pipeline.predict(context, prediction_length=horizon, num_samples=100)
        if getattr(samples, "ndim", None) == 3:
            median = samples[0].median(dim=0).values
        elif getattr(samples, "ndim", None) == 2:
            median = samples.median(dim=0).values
        else:
            raise FinanceModelError("Chronos returned an unexpected sample tensor shape.")
        result = [float(value) for value in median.detach().cpu().tolist()]
        if len(result) != horizon:
            raise FinanceModelError("Chronos returned a short forecast.")
        if any(not __import__("math").isfinite(value) or value <= -1.0 for value in result):
            raise FinanceModelError("Chronos returned invalid simple-return predictions.")
        return result

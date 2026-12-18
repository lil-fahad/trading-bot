"""Typed errors for the optional Quant application layer."""


class QuantStackError(RuntimeError):
    """Base class for a rejected or failed Quant run."""


class FeatureDisabledError(QuantStackError):
    """The requested Quant capability is disabled."""


class DataQualityError(QuantStackError):
    """Market data or its provenance failed validation."""


class OptionalDependencyError(QuantStackError):
    """An optional adapter dependency is unavailable."""


class UnsupportedExecutionError(QuantStackError):
    """Live execution is unsupported and must fail closed."""


class ConfigurationError(QuantStackError):
    """An invalid feature-flag or runtime configuration was supplied."""

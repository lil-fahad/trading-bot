"""Global chronological train/validation/test split with label-horizon purging."""
from __future__ import annotations

from dataclasses import dataclass
from .panel import PanelSample


@dataclass(frozen=True)
class ChronologicalSplit:
    train: tuple[PanelSample, ...]
    validation: tuple[PanelSample, ...]
    test: tuple[PanelSample, ...]
    validation_start: str
    test_start: str


def chronological_split(
    samples: list[PanelSample] | tuple[PanelSample, ...],
    *,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> ChronologicalSplit:
    if not 0.0 < validation_fraction < 0.4 or not 0.0 < test_fraction < 0.4:
        raise ValueError("validation and test fractions must each be between 0 and 0.4")
    if validation_fraction + test_fraction >= 0.6:
        raise ValueError("validation plus test fractions leave too little training data")
    ordered_dates = sorted({sample.as_of for sample in samples})
    if len(ordered_dates) < 20:
        raise ValueError("at least 20 distinct sample dates are required for chronological splitting")
    validation_index = int(len(ordered_dates) * (1.0 - validation_fraction - test_fraction))
    test_index = int(len(ordered_dates) * (1.0 - test_fraction))
    if validation_index <= 0 or test_index <= validation_index or test_index >= len(ordered_dates):
        raise ValueError("not enough distinct dates for the requested split")
    validation_start = ordered_dates[validation_index]
    test_start = ordered_dates[test_index]
    train = tuple(sample for sample in samples if sample.as_of < validation_start and sample.label_end < validation_start)
    validation = tuple(
        sample for sample in samples
        if validation_start <= sample.as_of < test_start and sample.label_end < test_start
    )
    test = tuple(sample for sample in samples if sample.as_of >= test_start)
    if not train or not validation or not test:
        raise ValueError("purged chronological split produced an empty partition")
    if max(sample.label_end for sample in train) >= validation_start:
        raise ValueError("training labels overlap validation period")
    if max(sample.label_end for sample in validation) >= test_start:
        raise ValueError("validation labels overlap test period")
    return ChronologicalSplit(train, validation, test, validation_start, test_start)

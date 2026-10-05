"""Contrato independente da origem dos dados."""

from collections.abc import Iterable
from typing import Protocol

from mirfusion.domain.models import GroundTruth, Track


class Dataset(Protocol):
    def tracks(self) -> Iterable[Track]: ...

    def groups(self) -> dict[str, list[str]]: ...

    def ground_truth(self) -> GroundTruth: ...

"""Minimal user-facing pure-element property targets."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

from ase.data import atomic_numbers

from nepflow.errors import ConfigurationError


@dataclass(frozen=True, slots=True)
class TargetRow:
    element: str
    phase: str
    property_name: str
    value: float

    @property
    def property_id(self) -> str:
        return f"{self.element}:{self.phase}:{self.property_name}"


def load_target_rows(path: Path) -> tuple[TargetRow, ...]:
    """Read headerless four-field CSV without scientific defaults or dispatch."""

    rows: dict[str, TargetRow] = {}
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            for raw in reader:
                if not raw or all(not item.strip() for item in raw):
                    continue
                if len(raw) != 4:
                    raise ConfigurationError(
                        f"{path}:{reader.line_num}: expected element,phase,property,value"
                    )
                element, phase, name, raw_value = (item.strip() for item in raw)
                if element not in atomic_numbers or atomic_numbers[element] <= 0:
                    raise ConfigurationError(f"{path}:{reader.line_num}: invalid pure element")
                if not phase or phase != phase.lower() or not name:
                    raise ConfigurationError(f"{path}:{reader.line_num}: invalid phase/property")
                try:
                    value = float(raw_value)
                except ValueError as exc:
                    raise ConfigurationError(
                        f"{path}:{reader.line_num}: invalid reference value"
                    ) from exc
                if not math.isfinite(value):
                    raise ConfigurationError(f"{path}:{reader.line_num}: nonfinite reference")
                row = TargetRow(element, phase, name, value)
                if row.property_id in rows:
                    raise ConfigurationError(
                        f"{path}:{reader.line_num}: duplicate target {row.property_id}"
                    )
                rows[row.property_id] = row
    except (OSError, UnicodeError, csv.Error) as exc:
        raise ConfigurationError(f"cannot read validation targets: {path}") from exc
    if not rows:
        raise ConfigurationError(f"validation target CSV is empty: {path}")
    return tuple(rows[key] for key in sorted(rows))


__all__ = ["TargetRow", "load_target_rows"]

"""SKU seating chart helpers for post-swap recognition.

``current_map.csv`` maps each original bin/SKU identity to its current bin.
Shelf-constrained recognition must use the *current* shelf, not the letter in
the SKU name.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence


def load_current_map(path: str | Path) -> Optional[Dict[str, str]]:
    """Load ``original_bin,current_bin`` CSV. Missing file → ``None`` (identity)."""
    map_path = Path(path)
    if not map_path.is_file():
        return None
    with map_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            return None
        fields = {name.strip().lower() for name in reader.fieldnames}
        if not {"original_bin", "current_bin"}.issubset(fields):
            raise ValueError(f"{map_path} must have original_bin,current_bin columns")
        mapping: Dict[str, str] = {}
        for row in reader:
            original = str(row["original_bin"]).strip().lower()
            current = str(row["current_bin"]).strip().lower()
            if original and current:
                mapping[original] = current
    return mapping or None


def load_current_map_from_model_dir(model_dir: str | Path) -> Optional[Dict[str, str]]:
    return load_current_map(Path(model_dir) / "current_map.csv")


def current_bin_for(label: str, current_map: Optional[Mapping[str, str]] = None) -> str:
    """Where the SKU currently sits; defaults to the label itself."""
    key = str(label).lower()
    if not current_map:
        return key
    return str(current_map.get(key, key)).lower()


def label_on_shelf(
    label: str,
    shelf: str,
    current_map: Optional[Mapping[str, str]] = None,
) -> bool:
    """True if this SKU currently occupies the observed shelf letter."""
    shelf_key = str(shelf).lower()
    if not shelf_key:
        return False
    return current_bin_for(label, current_map).startswith(shelf_key)


def labels_on_shelf(
    labels: Iterable[str],
    shelf: str,
    current_map: Optional[Mapping[str, str]] = None,
) -> list[str]:
    """Preserve input order; keep original SKU keys for centroid lookup."""
    return [lab for lab in labels if label_on_shelf(lab, shelf, current_map)]


def filter_centroid_dict(
    centroids: Mapping[str, object],
    shelf: str,
    current_map: Optional[Mapping[str, str]] = None,
) -> Dict[str, object]:
    """Subset of centroids currently sitting on ``shelf``."""
    keep = set(labels_on_shelf(centroids.keys(), shelf, current_map))
    return {lab: centroids[lab] for lab in centroids if lab in keep}

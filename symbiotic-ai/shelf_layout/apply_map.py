"""Apply a shelf-swap recommendation to a classifier folder via current_map.csv.

Consumes Nathan's decision outputs (``summary.json`` / ``move_transactions.csv``),
optionally accepts or rejects the proposal, then clones the baseline classifier
(centroids + metadata, never the embedding cache) and writes a one-to-one
``original_bin → current_bin`` map.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

CLASSIFIER_COPY_NAMES: Tuple[str, ...] = (
    "centroids.npy",
    "model_metadata.json",
    "final_assignments.csv",
    "hand_neutralizer.json",
    "centroid_stds.npy",
    "label_video_means.json",
    "clip_adapter.pt",
)

MAP_HEADER = ("original_bin", "current_bin")
TRANSACTION_FIELDS = ("sku", "from_shelf", "from_slot", "to_shelf", "to_slot")
_BIN_RE = re.compile(r"^[a-z]\d+$", re.IGNORECASE)


class ApplyMapError(ValueError):
    """Invalid layout, map, or classifier inputs."""


def bin_code(shelf: str, slot: str | int) -> str:
    """Join shelf letter and slot into a bin code like ``c22``."""
    return f"{str(shelf).lower()}{str(slot)}"


def layout_to_map(layout: Mapping[str, Mapping[str, object]]) -> Dict[str, str]:
    """Convert Nathan's ``sku → {shelf, slot}`` layout into original→current bins."""
    mapping: Dict[str, str] = {}
    for sku, location in layout.items():
        if not isinstance(location, Mapping):
            raise ApplyMapError(f"Layout entry for {sku!r} must be an object with shelf/slot")
        if "shelf" not in location or "slot" not in location:
            raise ApplyMapError(f"Layout entry for {sku!r} needs shelf and slot")
        mapping[str(sku).lower()] = bin_code(location["shelf"], location["slot"])
    return mapping


def map_to_layout(mapping: Mapping[str, str]) -> Dict[str, Dict[str, str]]:
    """Convert ``original_bin → current_bin`` into Nathan's layout shape."""
    layout: Dict[str, Dict[str, str]] = {}
    for original, current in mapping.items():
        code = str(current).lower()
        if len(code) < 2:
            raise ApplyMapError(f"Invalid current bin {current!r}")
        layout[str(original).lower()] = {"shelf": code[0], "slot": code[1:]}
    return layout


def layout_to_items(layout: Mapping[str, Mapping[str, object]]) -> List[Dict[str, str]]:
    """Snapshot ``items`` list from a complete layout (for the next decision call)."""
    items = []
    for sku in sorted(layout):
        location = layout[sku]
        items.append({
            "sku": str(sku).lower(),
            "shelf": str(location["shelf"]).lower(),
            "slot": str(location["slot"]),
        })
    return items


def load_summary(summary_path: Path) -> Dict[str, Any]:
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ApplyMapError(f"{summary_path} is not a JSON object")
    return dict(payload)


def load_layout_from_summary(summary_path: Path) -> Dict[str, Dict[str, object]]:
    """Read ``recommendation.layout`` from a shelf_layout ``summary.json``."""
    payload = load_summary(summary_path)
    recommendation = payload.get("recommendation")
    if not isinstance(recommendation, Mapping):
        raise ApplyMapError(f"{summary_path} has no recommendation object")
    layout = recommendation.get("layout")
    if not isinstance(layout, Mapping) or not layout:
        raise ApplyMapError(f"{summary_path} has no recommendation.layout")
    return {str(sku): value for sku, value in layout.items()}


def load_transactions_csv(path: Path) -> List[Dict[str, str]]:
    """Load ``move_transactions.csv`` rows."""
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ApplyMapError(f"{path} is empty")
        fields = {name.strip().lower() for name in reader.fieldnames}
        required = set(TRANSACTION_FIELDS)
        if not required.issubset(fields):
            raise ApplyMapError(f"{path} must have columns {','.join(TRANSACTION_FIELDS)}")
        rows: List[Dict[str, str]] = []
        for raw in reader:
            row = {key: str(raw[key]).strip() for key in TRANSACTION_FIELDS}
            if not row["sku"]:
                raise ApplyMapError(f"{path} has a blank sku")
            rows.append(row)
    return rows


def write_transactions_csv(path: Path, transactions: Sequence[Mapping[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(TRANSACTION_FIELDS), extrasaction="ignore")
        writer.writeheader()
        for row in transactions:
            writer.writerow({key: row.get(key, "") for key in TRANSACTION_FIELDS})


def apply_transactions_to_map(
    baseline: Mapping[str, str],
    transactions: Sequence[Mapping[str, object]],
) -> Dict[str, str]:
    """Apply relocation rows onto a baseline original→current map."""
    mapping = {str(k).lower(): str(v).lower() for k, v in baseline.items()}
    for row in transactions:
        sku = str(row["sku"]).lower()
        if sku not in mapping:
            raise ApplyMapError(f"Transaction sku {sku!r} is not in the baseline map")
        mapping[sku] = bin_code(row["to_shelf"], row["to_slot"])
    return mapping


def load_map_csv(path: Path) -> Dict[str, str]:
    """Load an existing ``current_map.csv``."""
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ApplyMapError(f"{path} is empty")
        fields = {name.strip().lower() for name in reader.fieldnames}
        if not {"original_bin", "current_bin"}.issubset(fields):
            raise ApplyMapError(f"{path} must have original_bin,current_bin columns")
        mapping: Dict[str, str] = {}
        for row in reader:
            original = str(row["original_bin"]).strip().lower()
            current = str(row["current_bin"]).strip().lower()
            if not original or not current:
                raise ApplyMapError(f"{path} has a blank map row")
            mapping[original] = current
    if not mapping:
        raise ApplyMapError(f"{path} has no map rows")
    return mapping


def write_map_csv(path: Path, mapping: Mapping[str, str]) -> None:
    """Write ``current_map.csv`` sorted by original bin."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(MAP_HEADER))
        writer.writeheader()
        for original in sorted(mapping):
            writer.writerow({"original_bin": original, "current_bin": mapping[original]})


def identity_map(bins: Iterable[str]) -> Dict[str, str]:
    return {str(b).lower(): str(b).lower() for b in bins}


def expected_bins_from_classifier(classifier_dir: Path) -> List[str]:
    """Prefer an existing map; otherwise use model_metadata labels."""
    map_path = classifier_dir / "current_map.csv"
    if map_path.is_file():
        return sorted(load_map_csv(map_path))
    meta_path = classifier_dir / "model_metadata.json"
    if not meta_path.is_file():
        raise ApplyMapError(f"{classifier_dir} needs current_map.csv or model_metadata.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    labels = meta.get("centroid_labels") or list((meta.get("label_to_idx") or {}).keys())
    if not labels:
        raise ApplyMapError(f"{meta_path} has no centroid labels")
    return sorted(str(label).lower() for label in labels)


def validate_map(
    mapping: Mapping[str, str],
    expected_bins: Optional[Sequence[str]] = None,
    *,
    require_warehouse_bins: bool = False,
) -> Dict[str, str]:
    """Require a one-to-one map. Optionally pin the exact bin set."""
    if not mapping:
        raise ApplyMapError("Map is empty")
    normalized = {str(k).lower(): str(v).lower() for k, v in mapping.items()}
    originals = list(normalized.keys())
    currents = list(normalized.values())
    if len(set(originals)) != len(originals):
        raise ApplyMapError("Map has duplicate original_bin values")
    if len(set(currents)) != len(currents):
        raise ApplyMapError("Map is not one-to-one: duplicate current_bin values")
    if expected_bins is not None:
        expected = {str(b).lower() for b in expected_bins}
        missing = expected - set(originals)
        extra = set(originals) - expected
        if missing or extra:
            raise ApplyMapError(
                "Map bins do not match classifier labels: "
                f"missing={sorted(missing)} extra={sorted(extra)}"
            )
        current_missing = expected - set(currents)
        if current_missing:
            raise ApplyMapError(
                "Map currents must be a permutation of the classifier bins: "
                f"missing={sorted(current_missing)}"
            )
    if require_warehouse_bins:
        bad = [b for b in list(originals) + list(currents) if not _BIN_RE.match(b)]
        if bad:
            raise ApplyMapError(f"Non-warehouse bin codes: {sorted(set(bad))}")
    if all(_BIN_RE.match(b) for b in list(originals) + list(currents)):
        def shelf_counts(bins: Iterable[str]) -> Dict[str, int]:
            counts: Dict[str, int] = {}
            for code in bins:
                counts[code[0]] = counts.get(code[0], 0) + 1
            return counts

        if shelf_counts(originals) != shelf_counts(currents):
            raise ApplyMapError("Map changes per-shelf occupancy counts")
    return normalized


def next_swap_dir(models_dir: Path, prefix: str = "classifier_swap_") -> Path:
    """Pick the next unused ``classifier_swap_NN`` directory under models_dir."""
    models_dir.mkdir(parents=True, exist_ok=True)
    used = []
    for path in models_dir.iterdir():
        if path.is_dir() and path.name.startswith(prefix):
            suffix = path.name[len(prefix):]
            if suffix.isdigit():
                used.append(int(suffix))
    index = max(used, default=0) + 1
    return models_dir / f"{prefix}{index:02d}"


def copy_classifier_files(source: Path, destination: Path) -> List[str]:
    """Copy classifier artifacts only (never ``.cache``)."""
    if not source.is_dir():
        raise ApplyMapError(f"Source classifier not found: {source}")
    destination.mkdir(parents=True, exist_ok=False)
    copied: List[str] = []
    for name in CLASSIFIER_COPY_NAMES:
        src = source / name
        if src.is_file():
            shutil.copy2(src, destination / name)
            copied.append(name)
    if "centroids.npy" not in copied:
        raise ApplyMapError(f"{source} is missing centroids.npy")
    if "model_metadata.json" not in copied:
        raise ApplyMapError(f"{source} is missing model_metadata.json")
    cache = destination / ".cache"
    if cache.exists():
        raise ApplyMapError("Refusing to create a classifier that contains .cache")
    return copied


def decision_provenance(summary: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Pull the handoff fields we care about out of Nathan's summary."""
    if not summary:
        return {}
    rec = summary.get("recommendation") if isinstance(summary.get("recommendation"), Mapping) else {}
    baseline = summary.get("baseline") if isinstance(summary.get("baseline"), Mapping) else {}
    search = summary.get("search") if isinstance(summary.get("search"), Mapping) else {}
    return {
        "decision_mode": summary.get("decision_mode"),
        "metric_type": summary.get("metric_type"),
        "step": summary.get("step"),
        "snapshot_hash": summary.get("snapshot_hash"),
        "model_hash": summary.get("model_hash"),
        "baseline_ambiguity_risk": baseline.get("ambiguity_risk"),
        "proposed_ambiguity_risk": rec.get("ambiguity_risk"),
        "predicted_risk_reduction": rec.get("predicted_risk_reduction"),
        "objective_change": rec.get("objective_change"),
        "moved_skus": rec.get("moved_skus"),
        "no_move_reason": search.get("no_move_reason"),
    }


def should_accept_decision(
    *,
    transactions: Sequence[Mapping[str, object]],
    summary: Optional[Mapping[str, Any]],
    accept_policy: str = "moves",
) -> Tuple[bool, str]:
    """Decide whether the simulator should apply this recommendation.

    Policies:
      - ``moves``: accept iff transactions is non-empty (default handoff behavior)
      - ``improve``: accept iff objective_change < 0 (label-free improvement)
      - ``always``: always accept (still writes identity on empty transactions)
      - ``never``: always reject
    """
    policy = accept_policy.lower().strip()
    if policy == "never":
        return False, "accept_policy=never"
    if policy == "always":
        return True, "accept_policy=always"
    if policy == "improve":
        if not summary or not isinstance(summary.get("recommendation"), Mapping):
            raise ApplyMapError("accept_policy=improve requires summary.json with recommendation")
        change = summary["recommendation"].get("objective_change")
        if change is None:
            raise ApplyMapError("summary recommendation is missing objective_change")
        if float(change) < 0:
            return True, f"objective_change={change} < 0"
        return False, f"objective_change={change} not improved"
    if policy == "moves":
        if transactions:
            return True, f"{len(transactions)} transactions"
        return False, "empty transactions (no move)"
    raise ApplyMapError(f"Unknown accept_policy {accept_policy!r}")


def load_decision_package(
    *,
    summary_json: Optional[Path] = None,
    decision_dir: Optional[Path] = None,
    transactions_csv: Optional[Path] = None,
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, str]], Optional[Dict[str, Dict[str, object]]]]:
    """Load Nathan's report pieces from a folder or explicit paths."""
    summary: Optional[Dict[str, Any]] = None
    transactions: List[Dict[str, str]] = []
    layout: Optional[Dict[str, Dict[str, object]]] = None

    if decision_dir is not None:
        decision_dir = Path(decision_dir)
        summary_path = decision_dir / "summary.json"
        tx_path = decision_dir / "move_transactions.csv"
        if not summary_path.is_file():
            raise ApplyMapError(f"{decision_dir} is missing summary.json")
        summary = load_summary(summary_path)
        layout = load_layout_from_summary(summary_path)
        if tx_path.is_file():
            transactions = load_transactions_csv(tx_path)
        elif isinstance(summary.get("transactions"), list):
            transactions = [
                {key: str(row.get(key, "")) for key in TRANSACTION_FIELDS}
                for row in summary["transactions"]
            ]
    else:
        if summary_json is not None:
            summary = load_summary(summary_json)
            layout = load_layout_from_summary(summary_json)
            if isinstance(summary.get("transactions"), list):
                transactions = [
                    {key: str(row.get(key, "")) for key in TRANSACTION_FIELDS}
                    for row in summary["transactions"]
                ]
        if transactions_csv is not None:
            transactions = load_transactions_csv(transactions_csv)

    return summary, transactions, layout


def resolve_mapping(
    *,
    summary_json: Optional[Path] = None,
    decision_dir: Optional[Path] = None,
    transactions_csv: Optional[Path] = None,
    map_csv: Optional[Path] = None,
    identity_from: Optional[Path] = None,
    baseline_classifier: Optional[Path] = None,
) -> Tuple[Dict[str, str], Optional[Dict[str, Any]], List[Dict[str, str]]]:
    """Build a map from Nathan's outputs or an explicit map/identity."""
    sources = [
        summary_json is not None,
        decision_dir is not None,
        transactions_csv is not None,
        map_csv is not None,
        identity_from is not None,
    ]
    if sum(1 for flag in sources if flag) != 1:
        raise ApplyMapError(
            "Provide exactly one of --decision-dir, --summary-json, "
            "--transactions-csv, --map-csv, or --identity"
        )

    if map_csv is not None:
        return load_map_csv(map_csv), None, []
    if identity_from is not None:
        return identity_map(expected_bins_from_classifier(identity_from)), None, []

    summary, transactions, layout = load_decision_package(
        summary_json=summary_json,
        decision_dir=decision_dir,
        transactions_csv=transactions_csv,
    )
    if layout is not None:
        return layout_to_map(layout), summary, transactions

    # transactions-only path: apply onto the source classifier's current map
    if baseline_classifier is None:
        raise ApplyMapError("--transactions-csv requires a source classifier baseline map")
    baseline_path = Path(baseline_classifier) / "current_map.csv"
    if baseline_path.is_file():
        baseline = load_map_csv(baseline_path)
    else:
        baseline = identity_map(expected_bins_from_classifier(Path(baseline_classifier)))
    return apply_transactions_to_map(baseline, transactions), summary, transactions


def apply_swap_map(
    *,
    source_classifier: Path,
    output_dir: Path,
    mapping: Mapping[str, str],
    require_warehouse_bins: bool = True,
    transactions: Optional[Sequence[Mapping[str, object]]] = None,
    summary: Optional[Mapping[str, Any]] = None,
    accepted: bool = True,
    accept_reason: str = "",
) -> Dict[str, object]:
    """Clone the classifier and write a validated ``current_map.csv``."""
    expected = expected_bins_from_classifier(source_classifier)
    validated = validate_map(
        mapping,
        expected,
        require_warehouse_bins=require_warehouse_bins,
    )
    if output_dir.exists():
        raise ApplyMapError(f"Output already exists: {output_dir}")
    copied = copy_classifier_files(source_classifier, output_dir)
    write_map_csv(output_dir / "current_map.csv", validated)
    tx_rows = list(transactions or [])
    if tx_rows:
        write_transactions_csv(output_dir / "move_transactions.csv", tx_rows)
    layout = map_to_layout(validated)
    (output_dir / "proposed_items.json").write_text(
        json.dumps(layout_to_items(layout), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    moved = sorted(sku for sku, current in validated.items() if sku != current)
    report: Dict[str, object] = {
        "accepted": accepted,
        "accept_reason": accept_reason,
        "source_classifier": str(source_classifier),
        "output_dir": str(output_dir),
        "copied_files": copied,
        "map_rows": len(validated),
        "moved_bins": moved,
        "moved_count": len(moved),
        "transaction_count": len(tx_rows),
        "current_map": str(output_dir / "current_map.csv"),
        "proposed_items": str(output_dir / "proposed_items.json"),
        "decision": decision_provenance(summary),
    }
    return report

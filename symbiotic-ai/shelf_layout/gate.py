"""Accuracy gate after applying a seating chart; Nathan handoff only on improve."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Union

from .accuracy import ScoreFn, score_shelf_constrained_accuracy
from .apply_map import (
    ApplyMapError,
    apply_swap_map,
    expected_bins_from_classifier,
    identity_map,
    layout_to_items,
    load_map_csv,
    map_to_layout,
    next_swap_dir,
    resolve_mapping,
)


def layout_fingerprint(
    transactions: Sequence[Mapping[str, object]],
    mapping: Optional[Mapping[str, str]] = None,
) -> str:
    """Stable id for a rejected/accepted seat change (anti-loop audit)."""
    if transactions:
        rows = sorted(
            (
                str(r.get("sku", "")).lower(),
                str(r.get("from_shelf", "")).lower(),
                str(r.get("from_slot", "")),
                str(r.get("to_shelf", "")).lower(),
                str(r.get("to_slot", "")),
            )
            for r in transactions
        )
        payload = {"transactions": rows}
    elif mapping:
        moved = sorted(
            (str(o).lower(), str(c).lower())
            for o, c in mapping.items()
            if str(o).lower() != str(c).lower()
        )
        payload = {"moved": moved}
    else:
        payload = {"transactions": []}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def baseline_items_from_classifier(classifier_dir: Path) -> List[Dict[str, str]]:
    map_path = classifier_dir / "current_map.csv"
    if map_path.is_file():
        mapping = load_map_csv(map_path)
    else:
        mapping = identity_map(expected_bins_from_classifier(classifier_dir))
    return layout_to_items(map_to_layout(mapping))


def build_next_snapshot(
    snapshot: Mapping[str, Any],
    *,
    items: Sequence[Mapping[str, str]],
    previous_decision: Mapping[str, Any],
) -> Dict[str, Any]:
    next_snap = dict(snapshot)
    next_snap["items"] = [dict(row) for row in items]
    next_snap["previous_decision"] = dict(previous_decision)
    return next_snap


def run_gate_handoff(
    *,
    source_classifier: Union[str, Path],
    output_dir: Union[str, Path],
    decision_dir: Optional[Union[str, Path]] = None,
    summary_json: Optional[Union[str, Path]] = None,
    transactions_csv: Optional[Union[str, Path]] = None,
    map_csv: Optional[Union[str, Path]] = None,
    candidate_dir: Optional[Union[str, Path]] = None,
    snapshot_path: Optional[Union[str, Path]] = None,
    videos_dir: Optional[Union[str, Path]] = None,
    picklist_json_dir: Optional[Union[str, Path]] = None,
    manual_labels_dir: Optional[Union[str, Path]] = None,
    ground_truth_csv: Optional[Union[str, Path]] = None,
    cache_dir: Optional[Union[str, Path]] = None,
    frame_skip: int = 4,
    compact_frame_indexing: str = "opencv0",
    allow_non_warehouse_bins: bool = False,
    score_fn: Optional[ScoreFn] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Apply seats, retest identification, promote only if accuracy rises.

    On promote: ``should_continue=True`` and Nathan handoff files.
    On reject: ``should_continue=False`` — do not re-call Nathan on the same inputs.
    """
    source = Path(source_classifier).resolve()
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    mapping, summary, transactions = resolve_mapping(
        summary_json=Path(summary_json) if summary_json else None,
        decision_dir=Path(decision_dir) if decision_dir else None,
        transactions_csv=Path(transactions_csv) if transactions_csv else None,
        map_csv=Path(map_csv) if map_csv else None,
        identity_from=None,
        baseline_classifier=source,
    )
    fingerprint = layout_fingerprint(transactions, mapping)

    if candidate_dir is None:
        candidate = next_swap_dir(source.parent)
    else:
        candidate = Path(candidate_dir).resolve()

    apply_report = apply_swap_map(
        source_classifier=source,
        output_dir=candidate,
        mapping=mapping,
        require_warehouse_bins=not allow_non_warehouse_bins,
        transactions=transactions,
        summary=summary,
        accepted=True,
        accept_reason="candidate_for_accuracy_gate",
    )

    scorer = score_fn or score_shelf_constrained_accuracy
    score_kwargs: Dict[str, Any] = {}
    if score_fn is None:
        missing = [
            name
            for name, val in (
                ("videos_dir", videos_dir),
                ("picklist_json_dir", picklist_json_dir),
                ("manual_labels_dir", manual_labels_dir),
                ("ground_truth_csv", ground_truth_csv),
            )
            if not val
        ]
        if missing:
            raise ApplyMapError(
                "gate-handoff scoring requires: " + ", ".join(missing)
            )
        score_kwargs = {
            "videos_dir": videos_dir,
            "picklist_json_dir": picklist_json_dir,
            "manual_labels_dir": manual_labels_dir,
            "ground_truth_csv": ground_truth_csv,
            "cache_dir": cache_dir,
            "frame_skip": frame_skip,
            "compact_frame_indexing": compact_frame_indexing,
            "verbose": verbose,
        }

    baseline_score = scorer(source, **score_kwargs)
    candidate_score = scorer(candidate, **score_kwargs)
    baseline_acc = float(baseline_score["accuracy"])
    candidate_acc = float(candidate_score["accuracy"])
    promoted = candidate_acc > baseline_acc

    if promoted:
        active = candidate
        items = json.loads((candidate / "proposed_items.json").read_text(encoding="utf-8"))
        reason = f"candidate_acc={candidate_acc:.6f} > baseline_acc={baseline_acc:.6f}"
        should_continue = True
    else:
        active = source
        items = baseline_items_from_classifier(source)
        reason = (
            f"candidate_acc={candidate_acc:.6f} not greater than "
            f"baseline_acc={baseline_acc:.6f}"
        )
        should_continue = False

    previous_decision = {
        "accepted": promoted,
        "reason": reason,
        "layout_fingerprint": fingerprint,
        "baseline_accuracy": baseline_acc,
        "candidate_accuracy": candidate_acc,
        "candidate_dir": str(candidate),
        "transaction_count": len(transactions),
    }

    report: Dict[str, Any] = {
        "should_continue": should_continue,
        "promoted": promoted,
        "accept_reason": reason,
        "active_model_dir": str(active),
        "source_classifier": str(source),
        "candidate_dir": str(candidate),
        "baseline": baseline_score,
        "candidate": candidate_score,
        "layout_fingerprint": fingerprint,
        "apply_report": apply_report,
        "previous_decision": previous_decision,
    }

    (out / "gate_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out / "items.json").write_text(
        json.dumps(items, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    if should_continue and snapshot_path is not None:
        snapshot = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
        if not isinstance(snapshot, dict):
            raise ApplyMapError("snapshot must be a JSON object")
        next_snap = build_next_snapshot(
            snapshot, items=items, previous_decision=previous_decision
        )
        (out / "next_snapshot.json").write_text(
            json.dumps(next_snap, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        report["next_snapshot"] = str(out / "next_snapshot.json")
        (out / "gate_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    if verbose:
        status = "PROMOTE" if promoted else "REJECT/STOP"
        print(
            f"gate-handoff {status}: {reason}\n"
            f"  active_model_dir={active}\n"
            f"  should_continue={should_continue}\n"
            f"  report={out / 'gate_report.json'}"
        )
    return report

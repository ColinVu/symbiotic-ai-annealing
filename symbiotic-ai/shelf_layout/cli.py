"""CLI harness for the simulator-facing shelf decision API."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from .apply_map import (
    ApplyMapError,
    apply_swap_map,
    decision_provenance,
    expected_bins_from_classifier,
    identity_map,
    load_map_csv,
    next_swap_dir,
    resolve_mapping,
    should_accept_decision,
)
from .engine import DecisionEngine, SnapshotError, load_model
from .gate import run_gate_handoff
from .label_free import AmbiguitySettings


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, fields: List[str], rows: List[Mapping[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _layout_shelves(candidate: Mapping[str, Any]) -> Dict[str, str]:
    return {sku: value["shelf"] for sku, value in candidate["layout"].items()}


def _retrospective(engine: DecisionEngine, truth: Mapping[str, str], recommendation: Mapping[str, Any]) -> Dict[str, Any]:
    base = engine.retrospective(truth, engine.baseline)
    changed = engine.retrospective(truth, _layout_shelves(recommendation))
    fixed = new = 0
    for oid, sku in truth.items():
        old_ok = base["predictions"][oid] == sku
        new_ok = changed["predictions"][oid] == sku
        fixed += not old_ok and new_ok
        new += old_ok and not new_ok
    return {"baseline_errors": base["errors"], "candidate_errors": changed["errors"],
            "count": base["count"], "fixed": fixed, "new_errors": new}


def _report(engine: DecisionEngine, command: str, output: Path, result: Optional[Dict[str, Any]],
            truth: Optional[Mapping[str, str]]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if engine.mode == "label_free":
        _label_free_report(engine, command, output, result, truth)
        return
    diag = engine.diagnostics()
    rec = result["recommendation"] if result else None
    summary: Dict[str, Any] = {"mode": command, "decision_mode": "legacy",
                               "metric_type": "legacy_proxy_errors", "step": engine.data["step"],
                               "snapshot_hash": engine.data["snapshot_hash"],
                               "model_hash": engine.model.fingerprint,
                               "observations": len(engine.observations),
                               "baseline": diag["baseline"], "recommendation": rec,
                               "settings": result["settings"] if result else None,
                               "search": result["search"] if result else None,
                               "interpretation": "In-simulation estimate on revealed observations; no new-video accuracy claim."}
    if engine.data.get("previous_decision") is not None:
        summary["previous_decision"] = engine.data["previous_decision"]
    if rec and truth is not None:
        summary["retrospective"] = _retrospective(engine, truth, rec)
    _write_json(output / "summary.json", summary)
    baseline_predictions = engine.score_current()["predictions"]
    proposed_layout = _layout_shelves(rec) if rec else engine.baseline
    proposed_predictions = (engine.score_current() if proposed_layout == engine.baseline
                            else engine.score(proposed_layout))["predictions"]
    sku_rows = []
    for sku, metrics in sorted(diag["per_sku"].items()):
        rows = [r for r in engine.observations if r["sku"] == sku]
        fixed = sum(baseline_predictions[r["id"]] != sku and proposed_predictions[r["id"]] == sku for r in rows)
        new = sum(baseline_predictions[r["id"]] == sku and proposed_predictions[r["id"]] != sku for r in rows)
        sku_rows.append({"sku": sku, "current_shelf": engine.baseline[sku],
                         "proposed_shelf": proposed_layout[sku], **metrics,
                         "proposed_proxy_errors": metrics["proxy_errors"] - fixed + new,
                         "fixed": fixed, "new_errors": new})
    _write_csv(output / "per_sku_metrics.csv",
               ["sku", "current_shelf", "proposed_shelf", "segments", "proxy_errors",
                "proposed_proxy_errors", "fixed", "new_errors", "own_distance_median", "own_distance_p90"],
               sku_rows)
    _write_csv(output / "confusing_pairs.csv",
               ["source", "target", "confusions", "source_segments", "directed_overlap_segments",
                "competitor_margin_p10", "centroid_cosine_distance", "same_shelf"],
               diag["confusing_pairs"])
    _write_csv(output / "confusion_evidence.csv",
               ["a", "b", "a_to_b", "b_to_a", "a_segments", "b_segments", "pair_count",
                "pair_rate", "same_shelf", "mean_assignment_confidence", "confidence_segments",
                "eligible", "exclusion_reasons"],
               [{**row, "exclusion_reasons": ";".join(row["exclusion_reasons"])}
                for row in diag["confusion_evidence"]])
    per_shelf = []
    for shelf in sorted(engine.data["capacities"]):
        rows = [r for r in engine.observations if proposed_layout[r["sku"]] == shelf]
        per_shelf.append({"shelf": shelf, "segments": len(rows),
                          "current_proxy_errors_for_destination_items": sum(baseline_predictions[r["id"]] != r["sku"] for r in rows),
                          "proposed_proxy_errors": sum(proposed_predictions[r["id"]] != r["sku"] for r in rows),
                          "fixed": sum(baseline_predictions[r["id"]] != r["sku"] and proposed_predictions[r["id"]] == r["sku"] for r in rows),
                          "new_errors": sum(baseline_predictions[r["id"]] == r["sku"] and proposed_predictions[r["id"]] != r["sku"] for r in rows)})
    _write_csv(output / "per_shelf_metrics.csv",
               ["shelf", "segments", "current_proxy_errors_for_destination_items", "proposed_proxy_errors", "fixed", "new_errors"], per_shelf)

    if result:
        candidate_rows = []
        for rank, candidate in enumerate(result["candidates"], 1):
            for sku, location in candidate["layout"].items():
                candidate_rows.append({"rank": rank, "objective": candidate["objective"],
                                       "proxy_errors": candidate["proxy_errors"], "moved_skus": candidate["moved_skus"],
                                       "sku": sku, "shelf": location["shelf"], "slot": location["slot"]})
        _write_csv(output / "candidate_layouts.csv",
                   ["rank", "objective", "proxy_errors", "moved_skus", "sku", "shelf", "slot"], candidate_rows)
        _write_csv(output / "move_transactions.csv",
                   ["sku", "from_shelf", "from_slot", "to_shelf", "to_slot"], result["transactions"])
        _write_csv(output / "decisions.csv",
                   ["step", "snapshot_hash", "baseline_proxy_errors", "proposed_proxy_errors", "moved_skus", "fixed", "new_errors"],
                   [{"step": result["step"], "snapshot_hash": result["snapshot_hash"],
                     "baseline_proxy_errors": result["baseline"]["errors"],
                     "proposed_proxy_errors": rec["proxy_errors"], "moved_skus": rec["moved_skus"],
                     "fixed": rec.get("fixed", 0), "new_errors": rec.get("new_errors", 0)}])

    lines = ["# Shelf decision simulation report", "", f"Step: {engine.data['step']}",
             f"Revealed segments: {len(engine.observations)}", "",
             f"Current proxy errors: {diag['baseline']['errors']}"]
    if rec:
        lines.extend([f"Proposed proxy errors: {rec['proxy_errors']}",
                      f"Items moved: {rec['moved_skus']}",
                      f"Proxy errors fixed: {rec.get('fixed', 0)}",
                      f"New proxy errors: {rec.get('new_errors', 0)}"])
        search = result["search"]
        lines.extend([f"Swap candidates generated: {search['total_generated_swaps']}",
                      f"Exact swap replays: {search['total_exact_swap_replays']}",
                      f"Fallback passes: {search['fallback_passes']}"])
        if rec["moved_skus"] == 0:
            lines.append(f"No-move reason: {search['no_move_reason']}")
    if "retrospective" in summary:
        ret = summary["retrospective"]
        lines.extend(["", "## Retrospective true-label analysis", "",
                      f"Current errors: {ret['baseline_errors']}; proposed errors: {ret['candidate_errors']}.",
                      f"Fixed: {ret['fixed']}; newly introduced: {ret['new_errors']}."])
    lines.extend(["", "## Interpretation", "",
                  "These are in-simulation estimates from existing observations. The decision used inferred SKU assignments, not hidden true labels. Moving bins may change future images; that effect belongs to the bin-change simulator.",
                  "", "## Reproducibility", "",
                  f"Snapshot SHA-256: `{engine.data['snapshot_hash']}`",
                  f"Model SHA-256: `{engine.model.fingerprint}`",
                  f"Settings: `{json.dumps(result['settings'], sort_keys=True) if result else 'analysis only'}`", ""])
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def _label_free_report(engine, command, output, result, truth):
    diag = engine.diagnostics()
    summary = {"mode": command, "decision_mode": "label_free", "metric_type": "ambiguity_risk",
               "step": engine.data["step"], "snapshot_hash": engine.data["snapshot_hash"],
               "model_hash": engine.model.fingerprint, **diag,
               "interpretation": "Uncalibrated predicted ambiguity risk; no recognition accuracy claim."}
    if result:
        summary.update(result)
    if truth is not None:
        # Shelf-only historical picks cannot be replayed under a proposed layout.
        summary["retrospective"] = {"baseline_only": engine.retrospective(truth, engine.baseline),
                                     "candidate_accuracy": None,
                                     "reason": "Post-move observations are required to measure outcome accuracy."}
    _write_json(output / "summary.json", summary)
    _write_json(output / "segment_evidence.json", diag["segment_evidence"])
    _write_csv(output / "ambiguity_evidence.csv",
               ["a", "b", "observed_shelf", "support", "observation_ids", "centroid_cosine_distance",
                "eligible", "exclusion_reasons"], diag["ambiguity_evidence"])
    if result:
        _write_csv(output / "move_transactions.csv",
                   ["sku", "from_shelf", "from_slot", "to_shelf", "to_slot"], result["transactions"])
        _write_csv(output / "candidate_layouts.csv",
                   ["rank", "objective", "ambiguity_risk", "moved_skus", "sku", "shelf", "slot"],
                   [{"rank": rank, "objective": c["objective"], "ambiguity_risk": c["ambiguity_risk"],
                     "moved_skus": c["moved_skus"], "sku": sku, **loc}
                    for rank, c in enumerate(result["candidates"], 1) for sku, loc in c["layout"].items()])
        _write_csv(output / "decisions.csv",
                   ["step", "metric_type", "baseline_ambiguity_risk", "proposed_ambiguity_risk", "moved_skus"],
                   [_decision_row(result)])
    lines = ["# Label-free shelf decision", "", summary["interpretation"], "",
             f"Current ambiguity risk: {diag['baseline']['ambiguity_risk']:.6f}",
             f"Unscorable segments: {len(diag['unscorable_segments'])}"]
    if result:
        rec = result["recommendation"]
        lines += [f"Proposed ambiguity risk: {rec['ambiguity_risk']:.6f}",
                  f"Predicted risk reduction: {rec['predicted_risk_reduction']:.6f}",
                  f"Objective change: {rec['objective_change']:.6f}", f"Items moved: {rec['moved_skus']}"]
        if not rec["moved_skus"]:
            lines.append(f"No-move reason: {result['search']['no_move_reason']}")
    lines += ["", "Thresholds and move cost require separate offline calibration.",
              "Actual outcome accuracy requires held-out labels and new post-move recordings."]
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _decision_row(result):
    rec = result["recommendation"]
    row = {"step": result["step"], "snapshot_hash": result["snapshot_hash"],
           "metric_type": result["metric_type"], "moved_skus": rec["moved_skus"]}
    if result["metric_type"] == "ambiguity_risk":
        row.update(baseline_ambiguity_risk=result["baseline"]["ambiguity_risk"],
                   proposed_ambiguity_risk=rec["ambiguity_risk"])
    else:
        row.update(baseline_proxy_errors=result["baseline"]["errors"], proposed_proxy_errors=rec["proxy_errors"])
    return row


def _engine(snapshot, model, args):
    return DecisionEngine(snapshot, model, mode=args.mode, ambiguity=AmbiguitySettings(
        max_candidate_distance=args.max_candidate_distance, max_score_gap=args.max_score_gap,
        min_support=args.min_ambiguity_support, geometry_scale=args.geometry_scale,
        observation_weight=args.observation_weight, fallback_min_risk=args.fallback_min_risk,
        sparse_history_segments=args.sparse_history_segments))


def _add_mode_options(parser):
    parser.add_argument("--mode", choices=("label_free", "legacy"), default="label_free")
    parser.add_argument("--max-candidate-distance", type=float, default=0.30)
    parser.add_argument("--max-score-gap", type=float, default=0.03)
    parser.add_argument("--min-ambiguity-support", type=int, default=3)
    parser.add_argument("--geometry-scale", type=float, default=0.10)
    parser.add_argument("--observation-weight", type=float, default=1.0)
    parser.add_argument("--fallback-min-risk", type=float, default=0.5)
    parser.add_argument("--sparse-history-segments", type=int, default=3)


def _add_search_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--search-mode", choices=("confusion", "all_pairs"), default="confusion")
    parser.add_argument("--min-pair-segments", type=int, default=5)
    parser.add_argument("--min-pair-confusions", type=int, default=2)
    parser.add_argument("--min-pair-rate", type=float, default=0.20)
    parser.add_argument("--max-confusion-pairs", type=int, default=10)
    parser.add_argument("--partners-per-shelf", type=int, default=5)
    parser.add_argument("--fallback-swap-budget", type=int, default=32)


def _search_options(args: argparse.Namespace) -> Dict[str, Any]:
    return {"search_mode": args.search_mode, "min_pair_segments": args.min_pair_segments,
            "min_pair_confusions": args.min_pair_confusions, "min_pair_rate": args.min_pair_rate,
            "max_confusion_pairs": args.max_confusion_pairs,
            "partners_per_shelf": args.partners_per_shelf,
            "fallback_swap_budget": args.fallback_swap_budget}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Simulated shelf-layout decision engine")
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "analyze", "recommend"):
        sub = subs.add_parser(name)
        _add_mode_options(sub)
        sub.add_argument("--snapshot", required=True, help="JSON snapshot with items and revealed observations")
        sub.add_argument("--model-dir", required=True, help="Saved centroid model directory")
        sub.add_argument("--output-dir", required=True)
        if name != "preflight":
            sub.add_argument("--truth-json", help="Optional ID-to-true-SKU mapping, used only after decisions")
        if name == "recommend":
            sub.add_argument("--move-cost", type=float, default=None)
            sub.add_argument("--max-moved", type=int, default=12)
            sub.add_argument("--cycle-pool-size", type=int, default=12)
            sub.add_argument("--swap-replay-limit", type=int, default=200)
            _add_search_options(sub)
    sim = subs.add_parser("simulate", help="Run decisions on simulator-provided snapshots in step order")
    _add_mode_options(sim)
    sim.add_argument("--snapshots-dir", required=True)
    sim.add_argument("--model-dir", required=True)
    sim.add_argument("--output-dir", required=True)
    sim.add_argument("--move-cost", type=float, default=None)
    sim.add_argument("--max-moved", type=int, default=12)
    sim.add_argument("--cycle-pool-size", type=int, default=12)
    sim.add_argument("--swap-replay-limit", type=int, default=200)
    _add_search_options(sim)
    apply = subs.add_parser(
        "apply-classifier",
        help="Accept Nathan's recommendation and write a classifier clone with current_map.csv",
    )
    apply.add_argument("--source-classifier", required=True, help="Baseline classifier directory")
    apply.add_argument(
        "--output-dir",
        help="New classifier folder (default: models/classifier_swap_NN next to the source)",
    )
    apply_src = apply.add_mutually_exclusive_group(required=True)
    apply_src.add_argument(
        "--decision-dir",
        help="Nathan recommend output folder (summary.json + move_transactions.csv)",
    )
    apply_src.add_argument("--summary-json", help="shelf_layout recommend summary.json")
    apply_src.add_argument(
        "--transactions-csv",
        help="move_transactions.csv applied onto the source classifier map",
    )
    apply_src.add_argument("--map-csv", help="Existing original_bin,current_bin CSV")
    apply_src.add_argument(
        "--identity",
        action="store_true",
        help="Write an identity map from the source classifier labels",
    )
    apply.add_argument(
        "--accept-policy",
        choices=("moves", "improve", "always", "never"),
        default="moves",
        help="moves=non-empty transactions; improve=objective_change<0; always/never override",
    )
    apply.add_argument(
        "--write-on-reject",
        action="store_true",
        help="Still clone with the source map when the proposal is rejected / no-move",
    )
    apply.add_argument(
        "--allow-non-warehouse-bins",
        action="store_true",
        help="Skip warehouse bin-code checks (for synthetic fixtures)",
    )
    gate = subs.add_parser(
        "gate-handoff",
        help="Apply seats, retest identification accuracy, promote only if accuracy rose",
    )
    gate.add_argument("--source-classifier", required=True)
    gate.add_argument("--output-dir", required=True, help="Writes gate_report.json / items.json")
    gate_src = gate.add_mutually_exclusive_group(required=True)
    gate_src.add_argument("--decision-dir")
    gate_src.add_argument("--summary-json")
    gate_src.add_argument("--transactions-csv")
    gate_src.add_argument("--map-csv")
    gate.add_argument("--candidate-dir", help="Classifier clone path (default: next classifier_swap_NN)")
    gate.add_argument("--snapshot", help="If promoted, write next_snapshot.json with new items")
    gate.add_argument("--videos-dir")
    gate.add_argument("--picklist-json-dir")
    gate.add_argument("--manual-labels-dir")
    gate.add_argument("--ground-truth-csv")
    gate.add_argument("--cache-dir", help="Embedding cache root (default: <source>/.cache)")
    gate.add_argument("--frame-skip", type=int, default=4)
    gate.add_argument("--compact-frame-indexing", default="opencv0")
    gate.add_argument("--allow-non-warehouse-bins", action="store_true")
    gate.add_argument(
        "--run-recommend",
        action="store_true",
        help="Only if promoted: run recommend on next_snapshot.json into <output-dir>/nathan_next",
    )
    gate.add_argument("--move-cost", type=float, default=None)
    gate.add_argument("--max-moved", type=int, default=12)
    gate.add_argument("--cycle-pool-size", type=int, default=12)
    gate.add_argument("--swap-replay-limit", type=int, default=200)
    _add_mode_options(gate)
    _add_search_options(gate)
    args = parser.parse_args(argv)
    if args.command == "gate-handoff":
        try:
            report = run_gate_handoff(
                source_classifier=args.source_classifier,
                output_dir=args.output_dir,
                decision_dir=args.decision_dir,
                summary_json=args.summary_json,
                transactions_csv=args.transactions_csv,
                map_csv=args.map_csv,
                candidate_dir=args.candidate_dir,
                snapshot_path=args.snapshot,
                videos_dir=args.videos_dir,
                picklist_json_dir=args.picklist_json_dir,
                manual_labels_dir=args.manual_labels_dir,
                ground_truth_csv=args.ground_truth_csv,
                cache_dir=args.cache_dir,
                frame_skip=args.frame_skip,
                compact_frame_indexing=args.compact_frame_indexing,
                allow_non_warehouse_bins=args.allow_non_warehouse_bins,
            )
            if args.run_recommend and report.get("should_continue"):
                next_snap = Path(args.output_dir) / "next_snapshot.json"
                if not next_snap.is_file():
                    raise ApplyMapError("--run-recommend needs --snapshot so next_snapshot.json exists")
                model = load_model(report["active_model_dir"])
                snapshot = json.loads(next_snap.read_text(encoding="utf-8"))
                engine = _engine(snapshot, model, args)
                result = engine.recommend(
                    move_cost=args.move_cost,
                    max_moved=args.max_moved,
                    cycle_pool_size=args.cycle_pool_size,
                    swap_replay_limit=args.swap_replay_limit,
                    **_search_options(args),
                )
                _report(engine, "recommend", Path(args.output_dir) / "nathan_next", result, None)
                print(f"Nathan recommend written under {Path(args.output_dir) / 'nathan_next'}")
            return 0 if report.get("should_continue") else 1
        except (ApplyMapError, OSError, json.JSONDecodeError, FileNotFoundError) as exc:
            print(f"shelf-layout gate-handoff: {exc}", file=sys.stderr)
            return 2
    if args.command == "apply-classifier":
        source = Path(args.source_classifier)
        output = Path(args.output_dir) if args.output_dir else next_swap_dir(source.parent)
        try:
            mapping, summary, transactions = resolve_mapping(
                summary_json=Path(args.summary_json) if args.summary_json else None,
                decision_dir=Path(args.decision_dir) if args.decision_dir else None,
                transactions_csv=Path(args.transactions_csv) if args.transactions_csv else None,
                map_csv=Path(args.map_csv) if args.map_csv else None,
                identity_from=source if args.identity else None,
                baseline_classifier=source,
            )
            # Identity / explicit map paths skip decision acceptance.
            if args.identity or args.map_csv:
                accepted, reason = True, "explicit map/identity"
            else:
                accepted, reason = should_accept_decision(
                    transactions=transactions,
                    summary=summary,
                    accept_policy=args.accept_policy,
                )
            if not accepted and not args.write_on_reject:
                report = {
                    "accepted": False,
                    "accept_reason": reason,
                    "source_classifier": str(source),
                    "output_dir": None,
                    "transaction_count": len(transactions),
                    "decision": decision_provenance(summary),
                }
                if args.output_dir:
                    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
                    report_path = Path(args.output_dir) / "apply_report.json"
                else:
                    report_path = source.parent / "apply_report_rejected.json"
                _write_json(report_path, report)
                print(
                    f"Rejected/no-move ({reason}); left {source} unchanged. "
                    f"Report: {report_path}"
                )
                return 0
            if not accepted and args.write_on_reject:
                map_path = source / "current_map.csv"
                mapping = load_map_csv(map_path) if map_path.is_file() else identity_map(
                    expected_bins_from_classifier(source)
                )
                transactions = []
            result = apply_swap_map(
                source_classifier=source,
                output_dir=output,
                mapping=mapping,
                require_warehouse_bins=not args.allow_non_warehouse_bins,
                transactions=transactions,
                summary=summary,
                accepted=accepted,
                accept_reason=reason,
            )
            _write_json(output / "apply_report.json", result)
            print(
                f"{'Accepted' if accepted else 'Rejected-but-wrote'} ({reason}): "
                f"{result['current_map']} "
                f"({result['map_rows']} rows, {result['moved_count']} moved) → {output}"
            )
            return 0
        except (ApplyMapError, OSError, json.JSONDecodeError) as exc:
            print(f"shelf-layout apply-classifier: {exc}", file=sys.stderr)
            return 2
    output = Path(args.output_dir)
    try:
        model = load_model(args.model_dir)
        if args.command == "simulate":
            paths = sorted(Path(args.snapshots_dir).glob("*.json"))
            if not paths:
                raise SnapshotError("No snapshot JSON files found")
            snapshots = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
            if any(not isinstance(x, dict) or not isinstance(x.get("step"), int) for x in snapshots):
                raise SnapshotError("Every simulation snapshot needs an integer step")
            snapshots.sort(key=lambda x: x.get("step", -1))
            if len({x.get("step") for x in snapshots}) != len(snapshots):
                raise SnapshotError("Simulation snapshots have duplicate steps")
            decisions = []
            for snapshot in snapshots:
                engine = _engine(snapshot, model, args)
                result = engine.recommend(move_cost=args.move_cost, max_moved=args.max_moved,
                                          cycle_pool_size=args.cycle_pool_size,
                                          swap_replay_limit=args.swap_replay_limit,
                                          **_search_options(args))
                step_dir = output / f"step_{engine.data['step']:06d}"
                _report(engine, "recommend", step_dir, result, None)
                rec = result["recommendation"]
                decisions.append({**_decision_row(result),
                                  "previous_decision": json.dumps(engine.data.get("previous_decision"), sort_keys=True)})
            output.mkdir(parents=True, exist_ok=True)
            _write_csv(output / "decisions.csv", ["step", "snapshot_hash", "metric_type", "baseline_ambiguity_risk",
                                                  "proposed_ambiguity_risk", "baseline_proxy_errors",
                                                  "proposed_proxy_errors", "moved_skus", "previous_decision"], decisions)
            _write_json(output / "summary.json", {"mode": "simulate", "steps": len(decisions),
                                                  "decisions": decisions,
                                                  "interpretation": "Each decision used its supplied revealed snapshot; ambiguity risk and legacy proxy errors are separate metrics."})
            return 0
        snapshot = json.loads(Path(args.snapshot).read_text(encoding="utf-8"))
        engine = _engine(snapshot, model, args)
        if args.command == "preflight":
            output.mkdir(parents=True, exist_ok=True)
            _write_json(output / "preflight.json", {"status": "ok", "step": engine.data["step"],
                                                     "skus": len(engine.labels), "observations": len(engine.observations),
                                                     "snapshot_hash": engine.data["snapshot_hash"],
                                                     "model_hash": model.fingerprint})
            return 0
        result = (engine.recommend(move_cost=args.move_cost, max_moved=args.max_moved,
                                   cycle_pool_size=args.cycle_pool_size,
                                   swap_replay_limit=args.swap_replay_limit,
                                   **_search_options(args))
                  if args.command == "recommend" else None)
        truth = json.loads(Path(args.truth_json).read_text(encoding="utf-8")) if args.truth_json else None
        if truth is not None and result is None:
            raise SnapshotError("--truth-json is supported only for recommend")
        _report(engine, args.command, output, result, truth)
        return 0
    except (SnapshotError, ValueError, OSError, json.JSONDecodeError) as exc:
        output.mkdir(parents=True, exist_ok=True)
        _write_json(output / "missing_inputs.json", {"status": "error", "message": str(exc)})
        print(f"shelf-layout: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

"""Accuracy-gate handoff: promote only when identification improves."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from shelf_layout.gate import layout_fingerprint, run_gate_handoff


def _write_mini_classifier(root: Path, labels: list[str]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / "centroids.npy", np.zeros((len(labels), 4)))
    (root / "model_metadata.json").write_text(
        json.dumps({"centroid_labels": labels, "label_to_idx": {l: i for i, l in enumerate(labels)}}),
        encoding="utf-8",
    )
    with (root / "current_map.csv").open("w", encoding="utf-8") as stream:
        stream.write("original_bin,current_bin\n")
        for label in labels:
            stream.write(f"{label},{label}\n")
    return root


def _write_decision_dir(root: Path, *, layout: dict, transactions: list) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    summary = {
        "decision_mode": "label_free",
        "metric_type": "ambiguity_risk",
        "step": 7,
        "baseline": {"ambiguity_risk": 1.0},
        "recommendation": {
            "layout": layout,
            "moved_skus": len(transactions),
            "ambiguity_risk": 0.8,
            "predicted_risk_reduction": 0.2,
            "objective_change": -0.1,
        },
        "transactions": transactions,
        "search": {"no_move_reason": None},
    }
    (root / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    with (root / "move_transactions.csv").open("w", encoding="utf-8") as stream:
        stream.write("sku,from_shelf,from_slot,to_shelf,to_slot\n")
        for row in transactions:
            stream.write(
                f"{row['sku']},{row['from_shelf']},{row['from_slot']},"
                f"{row['to_shelf']},{row['to_slot']}\n"
            )
    return root


_LAYOUT = {
    "c11": {"shelf": "c", "slot": "11"},
    "c12": {"shelf": "e", "slot": "22"},
    "e22": {"shelf": "c", "slot": "12"},
    "e11": {"shelf": "e", "slot": "11"},
}
_TX = [
    {"sku": "c12", "from_shelf": "c", "from_slot": "12", "to_shelf": "e", "to_slot": "22"},
    {"sku": "e22", "from_shelf": "e", "from_slot": "22", "to_shelf": "c", "to_slot": "12"},
]


class GateHandoffTests(unittest.TestCase):
    def test_fingerprint_stable(self):
        a = layout_fingerprint(_TX)
        b = layout_fingerprint(list(reversed(_TX)))
        self.assertEqual(a, b)

    def test_promote_when_accuracy_rises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = _write_mini_classifier(root / "classifier", ["c11", "c12", "e11", "e22"])
            decision = _write_decision_dir(root / "report", layout=_LAYOUT, transactions=_TX)
            snapshot = {
                "step": 7,
                "capacities": {"c": 2, "e": 2},
                "items": [
                    {"sku": "c11", "shelf": "c", "slot": "11"},
                    {"sku": "c12", "shelf": "c", "slot": "12"},
                    {"sku": "e11", "shelf": "e", "slot": "11"},
                    {"sku": "e22", "shelf": "e", "slot": "22"},
                ],
                "observations": [],
            }
            snap_path = root / "snapshot.json"
            snap_path.write_text(json.dumps(snapshot), encoding="utf-8")

            scores = {str(source.resolve()): {"accuracy": 0.50, "correct": 5, "total": 10}}

            def score_fn(model_dir, **_kwargs):
                key = str(Path(model_dir).resolve())
                if key not in scores:
                    return {"accuracy": 0.80, "correct": 8, "total": 10}
                return scores[key]

            report = run_gate_handoff(
                source_classifier=source,
                output_dir=root / "gate_out",
                decision_dir=decision,
                candidate_dir=root / "classifier_swap_01",
                snapshot_path=snap_path,
                score_fn=score_fn,
                verbose=False,
            )
            self.assertTrue(report["should_continue"])
            self.assertTrue(report["promoted"])
            self.assertEqual(Path(report["active_model_dir"]), (root / "classifier_swap_01").resolve())
            self.assertTrue((root / "gate_out" / "next_snapshot.json").is_file())
            next_snap = json.loads((root / "gate_out" / "next_snapshot.json").read_text())
            by_sku = {row["sku"]: row for row in next_snap["items"]}
            self.assertEqual(by_sku["c12"]["shelf"], "e")
            self.assertEqual(by_sku["c12"]["slot"], "22")
            self.assertTrue(next_snap["previous_decision"]["accepted"])

    def test_reject_stops_without_next_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = _write_mini_classifier(root / "classifier", ["c11", "c12", "e11", "e22"])
            decision = _write_decision_dir(root / "report", layout=_LAYOUT, transactions=_TX)

            def score_fn(model_dir, **_kwargs):
                path = Path(model_dir)
                if path.name == "classifier":
                    return {"accuracy": 0.70, "correct": 7, "total": 10}
                return {"accuracy": 0.60, "correct": 6, "total": 10}

            report = run_gate_handoff(
                source_classifier=source,
                output_dir=root / "gate_out",
                decision_dir=decision,
                candidate_dir=root / "classifier_swap_01",
                snapshot_path=root / "unused.json",
                score_fn=score_fn,
                verbose=False,
            )
            # snapshot file missing is fine on reject — should not write next_snapshot
            self.assertFalse(report["should_continue"])
            self.assertFalse(report["promoted"])
            self.assertEqual(Path(report["active_model_dir"]), source.resolve())
            self.assertFalse((root / "gate_out" / "next_snapshot.json").exists())
            gate = json.loads((root / "gate_out" / "gate_report.json").read_text())
            self.assertIn("layout_fingerprint", gate)

    def test_tie_does_not_promote(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = _write_mini_classifier(root / "classifier", ["c11", "c12", "e11", "e22"])
            decision = _write_decision_dir(root / "report", layout=_LAYOUT, transactions=_TX)

            def score_fn(model_dir, **_kwargs):
                return {"accuracy": 0.5, "correct": 1, "total": 2}

            report = run_gate_handoff(
                source_classifier=source,
                output_dir=root / "gate_out",
                decision_dir=decision,
                candidate_dir=root / "classifier_swap_01",
                score_fn=score_fn,
                verbose=False,
            )
            self.assertFalse(report["should_continue"])
            self.assertFalse(report["promoted"])


if __name__ == "__main__":
    unittest.main()

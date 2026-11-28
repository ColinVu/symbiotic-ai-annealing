"""Tests for classifier current_map.csv application from Nathan decisions."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from shelf_layout.apply_map import (
    ApplyMapError,
    apply_swap_map,
    apply_transactions_to_map,
    layout_to_items,
    layout_to_map,
    load_map_csv,
    next_swap_dir,
    resolve_mapping,
    should_accept_decision,
    validate_map,
)
from shelf_layout.cli import main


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


def _write_decision_dir(root: Path, *, layout: dict, transactions: list, objective_change: float = -0.1) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    summary = {
        "decision_mode": "label_free",
        "metric_type": "ambiguity_risk",
        "step": 7,
        "snapshot_hash": "abc",
        "model_hash": "def",
        "baseline": {"ambiguity_risk": 1.0},
        "recommendation": {
            "layout": layout,
            "moved_skus": len(transactions),
            "ambiguity_risk": 0.8,
            "predicted_risk_reduction": 0.2,
            "objective_change": objective_change,
        },
        "transactions": transactions,
        "search": {"no_move_reason": None if transactions else "no_improving_candidate"},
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


class ApplyMapTests(unittest.TestCase):
    def test_layout_to_map_and_validate_permutation(self):
        layout = {
            "c11": {"shelf": "c", "slot": "11"},
            "c12": {"shelf": "e", "slot": "22"},
            "e22": {"shelf": "c", "slot": "12"},
            "e11": {"shelf": "e", "slot": "11"},
        }
        mapping = layout_to_map(layout)
        self.assertEqual(mapping["c12"], "e22")
        validated = validate_map(mapping, ["c11", "c12", "e11", "e22"])
        self.assertEqual(validated["c12"], "e22")
        items = layout_to_items(layout)
        self.assertEqual(items[0]["sku"], "c11")

    def test_reject_non_bijection_and_occupancy_change(self):
        with self.assertRaises(ApplyMapError):
            validate_map({"c11": "c11", "c12": "c11"}, ["c11", "c12"])
        with self.assertRaises(ApplyMapError):
            validate_map({"c11": "e11", "c12": "e12"}, ["c11", "c12"])

    def test_accept_policies(self):
        ok, reason = should_accept_decision(transactions=[{"sku": "c11"}], summary=None, accept_policy="moves")
        self.assertTrue(ok)
        no, reason = should_accept_decision(transactions=[], summary=None, accept_policy="moves")
        self.assertFalse(no)
        summary = {"recommendation": {"objective_change": -0.05}}
        ok, _ = should_accept_decision(transactions=[], summary=summary, accept_policy="improve")
        self.assertTrue(ok)
        summary = {"recommendation": {"objective_change": 0.01}}
        no, _ = should_accept_decision(transactions=[{"sku": "x"}], summary=summary, accept_policy="improve")
        self.assertFalse(no)

    def test_decision_dir_apply_and_no_move(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp)
            source = _write_mini_classifier(models / "classifier", ["c11", "c12", "e11", "e22"])
            decision = _write_decision_dir(
                models / "report",
                layout={
                    "c11": {"shelf": "c", "slot": "11"},
                    "c12": {"shelf": "e", "slot": "22"},
                    "e22": {"shelf": "c", "slot": "12"},
                    "e11": {"shelf": "e", "slot": "11"},
                },
                transactions=[
                    {"sku": "c12", "from_shelf": "c", "from_slot": "12", "to_shelf": "e", "to_slot": "22"},
                    {"sku": "e22", "from_shelf": "e", "from_slot": "22", "to_shelf": "c", "to_slot": "12"},
                ],
            )
            mapping, summary, txs = resolve_mapping(decision_dir=decision, baseline_classifier=source)
            self.assertEqual(len(txs), 2)
            self.assertEqual(summary["metric_type"], "ambiguity_risk")
            out = models / "classifier_swap_01"
            result = apply_swap_map(
                source_classifier=source,
                output_dir=out,
                mapping=mapping,
                transactions=txs,
                summary=summary,
                accepted=True,
                accept_reason="2 transactions",
            )
            self.assertEqual(result["moved_count"], 2)
            self.assertTrue((out / "move_transactions.csv").is_file())
            self.assertTrue((out / "proposed_items.json").is_file())
            self.assertFalse((out / ".cache").exists())
            self.assertEqual(load_map_csv(out / "current_map.csv")["c12"], "e22")

            # Empty transactions => no-move reject via CLI
            no_move = _write_decision_dir(
                models / "report_nomove",
                layout={
                    "c11": {"shelf": "c", "slot": "11"},
                    "c12": {"shelf": "c", "slot": "12"},
                    "e11": {"shelf": "e", "slot": "11"},
                    "e22": {"shelf": "e", "slot": "22"},
                },
                transactions=[],
                objective_change=0.0,
            )
            code = main([
                "apply-classifier",
                "--source-classifier", str(source),
                "--decision-dir", str(no_move),
                "--output-dir", str(models / "should_not_exist"),
            ])
            self.assertEqual(code, 0)
            self.assertFalse((models / "should_not_exist" / "centroids.npy").exists())
            report = json.loads((models / "should_not_exist" / "apply_report.json").read_text())
            self.assertFalse(report["accepted"])

    def test_transactions_csv_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp)
            source = _write_mini_classifier(models / "classifier", ["c11", "c12", "e11", "e22"])
            tx = models / "moves.csv"
            tx.write_text(
                "sku,from_shelf,from_slot,to_shelf,to_slot\n"
                "c12,c,12,e,22\n"
                "e22,e,22,c,12\n",
                encoding="utf-8",
            )
            mapping, _, txs = resolve_mapping(transactions_csv=tx, baseline_classifier=source)
            self.assertEqual(apply_transactions_to_map(load_map_csv(source / "current_map.csv"), txs)["c12"], "e22")
            self.assertEqual(mapping["c12"], "e22")

    def test_cli_identity_and_next_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp)
            source = _write_mini_classifier(models / "classifier", ["c11", "e11"])
            self.assertEqual(next_swap_dir(models).name, "classifier_swap_01")
            code = main([
                "apply-classifier",
                "--source-classifier", str(source),
                "--identity",
                "--output-dir", str(models / "classifier_swap_01"),
            ])
            self.assertEqual(code, 0)
            self.assertEqual(load_map_csv(models / "classifier_swap_01" / "current_map.csv")["c11"], "c11")
            self.assertEqual(next_swap_dir(models).name, "classifier_swap_02")


if __name__ == "__main__":
    unittest.main()

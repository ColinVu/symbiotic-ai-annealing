"""Tests for current_map-aware shelf-constrained recognition."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from symbiote_weak_generalized.shelf_map import (
    current_bin_for,
    filter_centroid_dict,
    label_on_shelf,
    labels_on_shelf,
    load_current_map,
    load_current_map_from_model_dir,
)


class ShelfMapTests(unittest.TestCase):
    def test_identity_behavior(self):
        labels = ["c11", "c22", "e32"]
        self.assertEqual(labels_on_shelf(labels, "c"), ["c11", "c22"])
        self.assertTrue(label_on_shelf("c22", "c"))
        self.assertEqual(current_bin_for("c22"), "c22")

    def test_swap_moves_candidate_set(self):
        mapping = {"c22": "e32", "e32": "c22", "c11": "c11"}
        self.assertEqual(labels_on_shelf(["c11", "c22", "e32"], "c", mapping), ["c11", "e32"])
        self.assertEqual(labels_on_shelf(["c11", "c22", "e32"], "e", mapping), ["c22"])
        self.assertTrue(label_on_shelf("c22", "e", mapping))
        self.assertFalse(label_on_shelf("c22", "c", mapping))

    def test_filter_centroid_dict_follows_map(self):
        centroids = {
            "c11": np.array([1.0, 0.0]),
            "c22": np.array([0.0, 1.0]),
            "e32": np.array([-1.0, 0.0]),
        }
        mapping = {"c22": "e32", "e32": "c22", "c11": "c11"}
        on_c = filter_centroid_dict(centroids, "c", mapping)
        on_e = filter_centroid_dict(centroids, "e", mapping)
        self.assertEqual(set(on_c), {"c11", "e32"})
        self.assertEqual(set(on_e), {"c22"})

    def test_load_current_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "current_map.csv"
            path.write_text(
                "original_bin,current_bin\nc22,e32\ne32,c22\n",
                encoding="utf-8",
            )
            loaded = load_current_map(path)
            self.assertEqual(loaded["c22"], "e32")
            self.assertIsNone(load_current_map(Path(tmp) / "missing.csv"))

    def test_real_swap_classifier_map(self):
        models = Path("/Users/AarushMathad/Downloads/SYMBAI/models")
        swapped = models / "classifier_swap_02"
        if not (swapped / "current_map.csv").is_file():
            self.skipTest("classifier_swap_02 not present")
        mapping = load_current_map_from_model_dir(swapped)
        self.assertEqual(mapping["c22"], "e32")
        self.assertEqual(mapping["e32"], "c22")
        labels = list(mapping)
        self.assertIn("c22", labels_on_shelf(labels, "e", mapping))
        self.assertNotIn("c22", labels_on_shelf(labels, "c", mapping))


if __name__ == "__main__":
    unittest.main()

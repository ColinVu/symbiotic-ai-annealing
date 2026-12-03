"""Shelf-constrained identification accuracy for a classifier folder.

Uses ``current_map.csv`` when present so post-swap seating charts are scored the
same way the recognizer races shelf candidates.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np

ScoreFn = Callable[..., Dict[str, Any]]


def score_shelf_constrained_accuracy(
    model_dir: Union[str, Path],
    *,
    videos_dir: Union[str, Path],
    picklist_json_dir: Union[str, Path],
    manual_labels_dir: Union[str, Path],
    ground_truth_csv: Union[str, Path],
    cache_dir: Optional[Union[str, Path]] = None,
    frame_skip: int = 4,
    compact_frame_indexing: str = "opencv0",
    verbose: bool = False,
) -> Dict[str, Any]:
    """Return shelf-constrained Top-1 accuracy for ``model_dir``.

    Keys: ``accuracy``, ``correct``, ``total``, ``skipped_segments``, ``model_dir``.
    """
    from symbiote_weak_generalized.experiments.evaluator import _load_ground_truth_labels
    from symbiote_weak_generalized.pipelines.video_training import (
        _list_videos_in_folder,
        _load_picklists_nested_from_json,
        _process_single_video_from_cache,
    )
    from symbiote_weak_generalized.scripts.confusion_from_cache import (
        CachedCentroidPredictor,
        _shelf_for_stem,
    )
    from symbiote_weak_generalized.training.weak_supervision import spherical_mean

    model_path = Path(model_dir).resolve()
    cache_root = Path(cache_dir).resolve() if cache_dir else model_path / ".cache"
    gt_path = Path(ground_truth_csv).resolve()
    picklist_root = Path(picklist_json_dir).resolve()
    labels_root = Path(manual_labels_dir).resolve()

    if not model_path.is_dir():
        raise FileNotFoundError(f"model-dir not found: {model_path}")
    if not gt_path.is_file():
        raise FileNotFoundError(f"ground-truth-csv not found: {gt_path}")
    if not cache_root.is_dir():
        raise FileNotFoundError(f"cache-dir not found: {cache_root}")

    predictor = CachedCentroidPredictor(str(model_path))
    video_paths = _list_videos_in_folder(str(videos_dir))

    correct = 0
    total = 0
    skipped: List[Dict[str, Any]] = []

    for video_path in video_paths:
        stem = Path(video_path).stem
        shelf_prefix = _shelf_for_stem(stem)
        if shelf_prefix is None:
            skipped.append({"video_stem": stem, "reason": "unknown_shelf_digit"})
            continue

        json_path = picklist_root / f"{stem}.json"
        if not json_path.is_file():
            skipped.append({"video_stem": stem, "reason": "missing_picklist_json"})
            continue

        per_video_cache = cache_root / stem
        if not per_video_cache.is_dir():
            skipped.append({"video_stem": stem, "reason": "missing_cache_dir"})
            continue

        try:
            ground_truth = _load_ground_truth_labels(str(gt_path), stem)
        except ValueError:
            skipped.append({"video_stem": stem, "reason": "no_ground_truth"})
            continue
        if not ground_truth:
            skipped.append({"video_stem": stem, "reason": "empty_ground_truth"})
            continue

        picklists_nested = _load_picklists_nested_from_json(str(json_path))
        try:
            segments, _flat, _name = _process_single_video_from_cache(
                video_path,
                picklists_nested,
                str(per_video_cache),
                str(labels_root),
                True,
                compact_frame_indexing,
                frame_skip,
                verbose,
            )
        except SystemExit as exc:
            skipped.append({"video_stem": stem, "reason": f"cache_load:{exc}"})
            continue

        for seg in segments:
            if seg.is_placeholder or seg.embeddings.size == 0:
                skipped.append(
                    {
                        "video_stem": stem,
                        "segment_id": int(seg.segment_id),
                        "reason": "placeholder_or_empty",
                    }
                )
                continue
            if int(seg.segment_id) >= len(ground_truth):
                skipped.append(
                    {
                        "video_stem": stem,
                        "segment_id": int(seg.segment_id),
                        "reason": "segment_outside_gt",
                    }
                )
                continue
            true_label = str(ground_truth[int(seg.segment_id)]).lower()
            em = np.asarray(seg.embeddings, dtype=np.float64)
            processed = np.vstack(
                [predictor.postprocess_embedding(em[i]) for i in range(em.shape[0])]
            )
            mean_emb = spherical_mean(processed)
            pred, _conf = predictor.predict_constrained(mean_emb, shelf_prefix)
            total += 1
            if str(pred).lower() == true_label:
                correct += 1

    accuracy = float(correct) / float(total) if total else 0.0
    if verbose:
        print(
            f"shelf-constrained accuracy {accuracy:.4f} "
            f"({correct}/{total}) model={model_path}"
        )
    return {
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "skipped_segments": len(skipped),
        "skipped": skipped,
        "model_dir": str(model_path),
        "cache_dir": str(cache_root),
    }

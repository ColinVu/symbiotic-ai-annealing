# Classifier seating chart + accuracy gate

Status note for the apply / retest / Nathan handoff path (Aarush).

## Where we are in the pipeline

```text
Nathan recommend
       │
       ▼
apply seats → classifier clone + current_map.csv
       │
       ▼
retest shelf-constrained ID accuracy (baseline vs candidate)
       │
       ├── accuracy up  → promote classifier, write next snapshot items
       │                        │
       │                        ▼
       │                 Nathan recommend again (new model + layout)
       │
       └── accuracy not up → keep baseline, STOP
                             (do not re-call Nathan on the same inputs;
                              Nathan is deterministic for fixed snapshot/model)
```

Nathan proposes swaps. This path **does not** invent swaps. It:

1. Writes the proposed seating onto a classifier (`current_map.csv`).
2. Makes recognition use that seating chart (not the letter in the SKU name).
3. Retests identification on labeled cache data.
4. Only if accuracy rose, hands the updated classifier + `items` back to Nathan.

## What landed

| Piece | Role |
| --- | --- |
| `shelf_layout/apply_map.py` + `apply-classifier` | Clone classifier (no `.cache` copy); write `current_map.csv` / `proposed_items.json` from Nathan’s report |
| `symbiote_weak_generalized/shelf_map.py` | `original_bin → current_bin` helpers |
| Recognizer + annotate / confusion / evaluator | Shelf races use **current** seat via the map |
| `shelf_layout/accuracy.py` | Shelf-constrained Top-1 accuracy for a model dir |
| `shelf_layout/gate.py` + `gate-handoff` | Apply → retest both → promote or stop → Nathan handoff files |

## Run the gate

From `symbiotic-ai/`:

```bash
python -m shelf_layout gate-handoff \
  --source-classifier /path/to/models/classifier \
  --decision-dir /path/to/nathan_report \
  --videos-dir /path/to/videos \
  --picklist-json-dir /path/to/picklist_jsons \
  --manual-labels-dir /path/to/manual_labels \
  --ground-truth-csv /path/to/ground_truth.csv \
  --cache-dir /path/to/models/cache \
  --snapshot /path/to/snapshot.json \
  --output-dir /path/to/gate_out
```

- Exit `0` + `should_continue: true` → use `active_model_dir` and `next_snapshot.json` for the next Nathan `recommend`.
- Exit `1` + `should_continue: false` → rejection recorded in `gate_report.json` (`layout_fingerprint`); do not blind-replay Nathan.

Optional: `--run-recommend` only runs Nathan when the gate promoted.

## Not done yet

- Live gate run on the full C/E handoff cache (needs matching videos / GT / cache paths).
- Teaching Nathan to skip previously rejected layouts (taboo list) if you want multi-round search after a fail.
- Physical lab accuracy after real moves ([LAB_TEST_PROTOCOL.md](LAB_TEST_PROTOCOL.md)).
- Nathan threshold calibration; gate uses measured ID accuracy, not ambiguity risk.

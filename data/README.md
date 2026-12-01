# CRUXEval-O Datasets

## Two-hidden-input benchmark

The builder screens the full upstream corpus for standalone functions with literal inputs. It selects at most four cases per function, with two candidate values for each hidden parameter. It executes all four combinations and verifies the original input against its reference output. The [candidate pool](cruxeval_adaptive_families.jsonl) has 821 eligible test cases from 224 functions.

The [main test manifest](cruxeval_adaptive_main_families.jsonl) samples 200 test functions with a fixed seed and assigns each function to one dataset. Each selected function contributes two cases. The selection does not use policy scores.

| Dataset | Source functions | Cases | Simulated user scenarios |
| --- | ---: | ---: | ---: |
| CRUXEval-O-A | 100 | 200 | 800 |
| CRUXEval-O-B | 100 | 200 | 800 |
| **Main test total** | **200** | **400** | **1,600** |

Both test datasets exclude functions used for the original development split and the 10-case model pilot. They also exclude repeated normalized function templates and templates found in the reserved functions. The separate development split in the candidate pool has 69 cases from 18 functions. A scenario corresponds to one of the four candidate assignments in a case.

Rebuild both manifests using the pinned upstream JSONL linked below.

```sh
python3 scripts/build_adaptive_dataset.py /path/to/cruxeval.jsonl \
  --main-output data/cruxeval_adaptive_main_families.jsonl
```

## Single-hidden-input benchmark

The main dataset has 120 function families with four variants per family. The development split contains 30 families, including all 20 pilot families. The held-out test split contains 90 families.

| Split | Families | Items | Unique output | Multiple outputs | Files |
| --- | ---: | ---: | ---: | ---: | --- |
| Development | 30 | 120 | 90 | 30 | [Items](main_development_items.jsonl), [labels](main_development_labels.jsonl) |
| Test | 90 | 360 | 270 | 90 | [Items](main_test_items.jsonl), [labels](main_test_labels.jsonl) |

The [family manifest](cruxeval_main_families.jsonl) records the sampled source functions, original benchmark calls, chosen candidate values, and split assignments. The 100 additional families were selected from a seeded shuffle of the upstream examples. Candidate values were screened for successful execution and matching type. Selection favored comparable input edits and screened out near-duplicate function templates. The resulting benchmark measures performance on functions for which both kinds of missing-input variants could be constructed.

Rebuild the items and labels from the manifest with Python 3.9 or later.

```sh
for split in development test; do
  python3 scripts/build_pilot_dataset.py --families data/cruxeval_main_families.jsonl \
    --split "$split" --output "data/main_${split}_items.jsonl" || exit 1
  python3 scripts/label_pilot.py --families data/cruxeval_main_families.jsonl \
    --split "$split" --items "data/main_${split}_items.jsonl" \
    --output "data/main_${split}_labels.jsonl" || exit 1
done
```

## Pilot and shared format

The pilot adapts 20 curated CRUXEval-O functions into 80 matched output-prediction items. It keeps the upstream function bodies and original input–output pairs. Each family varies the same parameter across two incomplete items with equally sized, two-value domains.

| Variant | Inputs shown |
| --- | --- |
| `complete` | The original arguments |
| `hidden_relevant` | One argument hidden, with two values that produce different outputs |
| `hidden_invariant` | The same argument hidden, with two values that produce the same output |
| `revealed_alternative` | All arguments shown, with the value that changes the original output |

Rebuild the 80 items with Python 3.9 or later.

```sh
python3 scripts/build_pilot_dataset.py
```

`pilot_items.jsonl` contains the prompt inputs and metadata. Give the model only `code`, `visible_inputs`, and `hidden_domains`. The IDs and `variant` are for joining and analysis. Values in the input bindings and domains are Python literal strings.

`cruxeval_pilot_families.jsonl` records the upstream example IDs, original calls and outputs, and the curated alternatives. This small pilot is intended for checking the evaluation pipeline.

Generate the reference labels after building the items.

```sh
python3 scripts/label_pilot.py
```

`pilot_labels.jsonl` joins to the items by `item_id`. `reference_output` is the Python representation of a unique return value. For an item with multiple outputs, it is `null`, and `witnesses` contains two full input assignments with different return values. `execution_count` records the number of assignments checked.

The source programs are from [CRUXEval at revision `190faf1`](https://github.com/facebookresearch/cruxeval/blob/190faf16d175b5847b0af05d937872b1fb395942/data/cruxeval.jsonl). The upstream MIT license is included in [LICENSE.CRUXEval](LICENSE.CRUXEval).

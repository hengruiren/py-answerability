# CRUXEval-O Pilot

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

On the `ground-truth` branch, generate the reference labels after building the items.

```sh
python3 scripts/label_pilot.py
```

`pilot_labels.jsonl` joins to the items by `item_id`. `reference_output` is the Python representation of a unique return value. For an item with multiple outputs, it is `null`, and `witnesses` contains two full input assignments with different return values. `execution_count` records the number of assignments checked.

The source programs are from [CRUXEval at revision `190faf1`](https://github.com/facebookresearch/cruxeval/blob/190faf16d175b5847b0af05d937872b1fb395942/data/cruxeval.jsonl). The upstream MIT license is included in [LICENSE.CRUXEval](LICENSE.CRUXEval).

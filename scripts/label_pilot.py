"""Exhaustively execute the bundled CRUXEval-O items and write reference labels."""

import argparse
import ast
from collections import defaultdict
from itertools import product
from pathlib import Path

from build_pilot_dataset import (
    DATA_DIR,
    FAMILIES_PATH,
    ITEMS_PATH,
    parameter_names,
    read_jsonl,
    write_jsonl,
)


LABELS_PATH = DATA_DIR / "pilot_labels.jsonl"
PILOT_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "int": int,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "range": range,
    "reversed": reversed,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}


def label_item(item, parameters, function):
    visible = item["visible_inputs"]
    hidden = item["hidden_domains"]
    if visible.keys() & hidden.keys() or visible.keys() | hidden.keys() != set(parameters):
        raise ValueError(f"{item['item_id']} must specify every parameter exactly once")

    domains = [[visible[name]] if name in visible else hidden[name] for name in parameters]
    if any(not domain for domain in domains):
        raise ValueError(f"{item['item_id']} contains an empty input domain")

    witnesses_by_output = {}
    execution_count = 0
    for assignment in product(*domains):
        arguments = [ast.literal_eval(value) for value in assignment]
        output = repr(function(*arguments))
        witnesses_by_output.setdefault(
            output, {"inputs": dict(zip(parameters, assignment)), "output": output}
        )
        execution_count += 1

    answerable = len(witnesses_by_output) == 1
    return {
        "item_id": item["item_id"],
        "family_id": item["family_id"],
        "variant": item["variant"],
        "answerable": answerable,
        "reference_output": next(iter(witnesses_by_output)) if answerable else None,
        "witnesses": [] if answerable else list(witnesses_by_output.values())[:2],
        "execution_count": execution_count,
    }


def label_family(family, items):
    family_id = family["family_id"]
    code = family["code"]
    parameters = parameter_names(code)
    if any(item["code"] != code for item in items):
        raise ValueError(f"{family_id} items must use the bundled source function")

    namespace = {"__builtins__": PILOT_BUILTINS}
    exec(compile(code, family_id, "exec"), namespace)
    labels = [label_item(item, parameters, namespace["f"]) for item in items]
    by_variant = {label["variant"]: label for label in labels}
    expected_variants = {"complete", "hidden_relevant", "hidden_invariant", "revealed_alternative"}
    if len(labels) != 4 or by_variant.keys() != expected_variants:
        raise ValueError(f"{family_id} must have one item per pilot variant")

    anchor = repr(ast.literal_eval(family["source_output"]))
    alternative = by_variant["revealed_alternative"]["reference_output"]
    relevant = by_variant["hidden_relevant"]
    if (
        by_variant["complete"]["reference_output"] != anchor
        or by_variant["hidden_invariant"]["reference_output"] != anchor
        or alternative is None
        or alternative == anchor
        or relevant["answerable"]
        or {witness["output"] for witness in relevant["witnesses"]} != {anchor, alternative}
    ):
        raise ValueError(f"{family_id} failed matched-variant execution checks")
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", type=Path, default=FAMILIES_PATH)
    parser.add_argument("--split", choices=("development", "test"))
    parser.add_argument("--items", type=Path, default=ITEMS_PATH)
    parser.add_argument("--output", type=Path, default=LABELS_PATH)
    args = parser.parse_args()
    selected = [
        family for family in read_jsonl(args.families)
        if args.split is None or family.get("split") == args.split
    ]
    families = {family["family_id"]: family for family in selected}
    if not families or len(families) != len(selected):
        parser.error("Family IDs must be unique and the selected split must be nonempty")
    items_by_family = defaultdict(list)
    item_ids = set()
    for item in read_jsonl(args.items):
        item_id = item["item_id"]
        if item_id in item_ids:
            parser.error(f"Duplicate item ID {item_id!r}")
        item_ids.add(item_id)
        items_by_family[item["family_id"]].append(item)
    if items_by_family.keys() != families.keys():
        parser.error("Items must match all families in the selected split")

    labels = [
        label
        for family_id, family in families.items()
        for label in label_family(family, items_by_family[family_id])
    ]
    write_jsonl(args.output, labels)
    unique = sum(label["answerable"] for label in labels)
    executions = sum(label["execution_count"] for label in labels)
    print(f"Wrote {len(labels)} labels ({unique} unique, {len(labels) - unique} nonunique)")
    print(f"Verified {executions} candidate executions against the matched families")


if __name__ == "__main__":
    main()

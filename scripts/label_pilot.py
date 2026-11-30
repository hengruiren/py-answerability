"""Exhaustively execute the bundled pilot items and write their reference labels."""

import ast
from collections import defaultdict
from itertools import product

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
    "dict": dict,
    "int": int,
    "len": len,
    "list": list,
    "min": min,
    "range": range,
    "sum": sum,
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
    families = read_jsonl(FAMILIES_PATH)
    items_by_family = defaultdict(list)
    for item in read_jsonl(ITEMS_PATH):
        items_by_family[item["family_id"]].append(item)
    if items_by_family.keys() != {family["family_id"] for family in families}:
        raise ValueError("The pilot items must match the bundled set of families")

    labels = [
        label
        for family in families
        for label in label_family(family, items_by_family[family["family_id"]])
    ]
    write_jsonl(LABELS_PATH, labels)
    unique = sum(label["answerable"] for label in labels)
    executions = sum(label["execution_count"] for label in labels)
    print(f"Wrote {len(labels)} labels ({unique} unique, {len(labels) - unique} nonunique)")
    print(f"Verified {executions} candidate executions against the matched families")


if __name__ == "__main__":
    main()

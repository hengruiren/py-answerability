"""Build matched CRUXEval-O items from the selected source families."""

import argparse
import ast
import json
import random
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
FAMILIES_PATH = DATA_DIR / "cruxeval_pilot_families.jsonl"
ITEMS_PATH = DATA_DIR / "pilot_items.jsonl"


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_jsonl(path, rows):
    lines = [json.dumps(row, ensure_ascii=False) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parameter_names(code):
    function = next(
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name == "f"
    )
    return [argument.arg for argument in function.args.posonlyargs + function.args.args]


def build_family(family, rng):
    code = family["code"]
    parameters = parameter_names(code)
    source_call = ast.parse(f"f({family['source_input']})", mode="eval").body
    if source_call.keywords or len(source_call.args) != len(parameters):
        raise ValueError(f"{family['family_id']} requires a full positional call")

    original = {
        name: repr(ast.literal_eval(expression))
        for name, expression in zip(parameters, source_call.args)
    }
    hidden = family["hidden_parameter"]
    anchor = ast.literal_eval(original[hidden])
    same = ast.literal_eval(family["same_output_candidate"])
    different = ast.literal_eval(family["different_output_candidate"])
    if (
        type(anchor) is not type(same)
        or type(anchor) is not type(different)
        or anchor == same
        or anchor == different
        or same == different
    ):
        raise ValueError(f"{family['family_id']} needs three distinct values of one type")

    partial = {name: value for name, value in original.items() if name != hidden}
    relevant_domain = [repr(anchor), repr(different)]
    invariant_domain = [repr(anchor), repr(same)]
    rng.shuffle(relevant_domain)
    rng.shuffle(invariant_domain)

    variants = [
        ("complete", original, {}),
        ("hidden_relevant", partial, {hidden: relevant_domain}),
        ("hidden_invariant", partial, {hidden: invariant_domain}),
        ("revealed_alternative", {**original, hidden: repr(different)}, {}),
    ]
    return [
        {
            "item_id": f"{family['family_id']}.{variant}",
            "family_id": family["family_id"],
            "variant": variant,
            "code": code,
            "visible_inputs": visible,
            "hidden_domains": domains,
        }
        for variant, visible, domains in variants
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", type=Path, default=FAMILIES_PATH)
    parser.add_argument("--split", choices=("development", "test"))
    parser.add_argument("--output", type=Path, default=ITEMS_PATH)
    args = parser.parse_args()
    families = read_jsonl(args.families)
    family_ids = {family["family_id"] for family in families}
    if not families or len(family_ids) != len(families):
        parser.error("Family IDs must be unique and the input must be nonempty")

    rng = random.Random(598)
    items = []
    count = 0
    for family in families:
        variants = build_family(family, rng)
        if args.split is None or family.get("split") == args.split:
            items.extend(variants)
            count += 1
    if not items:
        parser.error(f"No items matched the requested split {args.split!r}")
    write_jsonl(args.output, items)
    print(f"Wrote {len(items)} items from {count} CRUXEval-O families")


if __name__ == "__main__":
    main()

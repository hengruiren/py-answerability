"""Build a capped, execution-checked two-hidden-input set from CRUXEval-O."""

import argparse
import ast
from collections import Counter
from itertools import combinations, product
from pathlib import Path
import random
import signal

from analyze_pilot import literal_value_equal
from build_pilot_dataset import parameter_names, read_jsonl, write_jsonl
from evaluate_adaptive_clarification import (
    ADAPTIVE_FAMILIES,
    MAIN_FAMILIES,
    alternatives,
    evaluate_worlds,
    execution_timeout,
    generate_cases,
)
from label_pilot import PILOT_BUILTINS


MAX_CASES_PER_FUNCTION = 4
MAIN_FUNCTIONS_PER_DATASET = 100
MAIN_CASES_PER_FUNCTION = 2
SUPPORTED_NODES = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign,
    ast.AugAssign, ast.If, ast.IfExp, ast.For, ast.While, ast.Break, ast.Continue,
    ast.Pass, ast.Expr, ast.Assert, ast.Name, ast.Constant, ast.List, ast.Tuple,
    ast.Dict, ast.Set, ast.Subscript, ast.Slice, ast.Index, ast.Call, ast.keyword,
    ast.Attribute, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.ListComp,
    ast.GeneratorExp, ast.SetComp, ast.DictComp, ast.comprehension, ast.JoinedStr,
    ast.FormattedValue, ast.Lambda, ast.operator, ast.unaryop, ast.boolop, ast.cmpop,
    ast.expr_context,
)
METHODS = set("""
    append capitalize casefold clear copy count endswith extend find format get
    index insert isalnum isalpha isascii isdecimal isdigit isidentifier islower
    isnumeric isspace istitle isupper items join keys ljust lower lstrip pop
    popitem remove replace reverse rfind rindex rjust rpartition rsplit rstrip
    sort split startswith strip swapcase title update upper values zfill
""".split())


def supported_function(tree):
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return False
    function = tree.body[0]
    args = function.args
    if (function.name != "f" or function.decorator_list or function.returns
            or args.defaults or args.kwonlyargs or args.vararg or args.kwarg):
        return False
    for node in ast.walk(tree):
        if not isinstance(node, SUPPORTED_NODES):
            return False
        if isinstance(node, ast.arg) and node.annotation:
            return False
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            return False
        if isinstance(node, ast.Attribute) and node.attr not in METHODS:
            return False
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id not in PILOT_BUILTINS:
                    return False
            elif not isinstance(node.func, ast.Attribute):
                return False
    return True


def template(code):
    tree = ast.parse(code)
    identifiers = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id not in PILOT_BUILTINS:
            node.id = identifiers.setdefault(node.id, f"_v{len(identifiers)}")
        elif isinstance(node, ast.arg):
            node.arg = identifiers.setdefault(node.arg, f"_v{len(identifiers)}")
        elif isinstance(node, ast.Constant):
            node.value = type(node.value).__name__
    return ast.dump(tree)


def candidate_cases(row):
    code = row["code"]
    try:
        tree = ast.parse(code)
        if not supported_function(tree):
            return []
        names = parameter_names(code)
        call = ast.parse(f"f({row['input']})", mode="eval").body
        if len(names) != len(call.args) or len(names) < 2 or call.keywords:
            return []
        original = {name: ast.literal_eval(arg) for name, arg in zip(names, call.args)}
        reference = ast.literal_eval(row["output"])
    except (ValueError, SyntaxError):
        return []

    options = []
    for first, second in combinations(names, 2):
        for a, b in product(alternatives(original[first]), alternatives(original[second])):
            options.append({
                first: [repr(original[first]), repr(a)],
                second: [repr(original[second]), repr(b)],
            })
    random.Random(f"598:{row['id']}").shuffle(options)

    cases = []
    for domains in options:
        try:
            worlds = evaluate_worlds(row["id"], code, original, tuple(domains), domains)
        except (ArithmeticError, AttributeError, IndexError, KeyError, NameError,
                TypeError, ValueError, SyntaxError, AssertionError, TimeoutError):
            continue
        if not literal_value_equal(worlds[0].output, reference):
            continue
        cases.append(domains)
        if len(cases) == MAX_CASES_PER_FUNCTION:
            break
    return cases


def select_main_datasets(families):
    eligible = sorted(
        (row for row in families if row["split"] == "test"
         and len(row["case_domains"]) >= MAIN_CASES_PER_FUNCTION),
        key=lambda row: row["family_id"],
    )
    required = 2 * MAIN_FUNCTIONS_PER_DATASET
    if len(eligible) < required:
        raise ValueError(f"Need {required} eligible test functions, found {len(eligible)}")
    sampled = random.Random(598).sample(eligible, required)
    return [
        {**row, "dataset": ("A", "B")[index % 2],
         "case_domains": row["case_domains"][:MAIN_CASES_PER_FUNCTION]}
        for index, row in enumerate(sampled)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Pinned upstream CRUXEval JSONL file.")
    parser.add_argument("--output", type=Path, default=ADAPTIVE_FAMILIES)
    parser.add_argument("--main-output", type=Path, help="Also write the 400-case main test manifest.")
    args = parser.parse_args()
    if args.main_output and args.output.resolve() == args.main_output.resolve():
        parser.error("Use different paths for the candidate pool and the main test manifest")
    rows = read_jsonl(args.source)
    if not rows or len({row["id"] for row in rows}) != len(rows):
        parser.error("Expected a nonempty upstream file with unique IDs")

    original_families = read_jsonl(MAIN_FAMILIES)
    pilot, _ = generate_cases(original_families, "test")
    development = {row["family_id"] for row in original_families if row["split"] == "development"}
    development.update(case.family_id for case in pilot[:10])
    seen_templates = {
        template(row["code"]) for row in original_families if row["family_id"] in development
    }
    selected = []
    old_handler = signal.signal(signal.SIGALRM, execution_timeout)
    try:
        for row in rows:
            cases = candidate_cases(row)
            if not cases:
                continue
            split = "development" if row["id"] in development else "test"
            fingerprint = template(row["code"])
            if split == "test" and fingerprint in seen_templates:
                continue
            seen_templates.add(fingerprint)
            selected.append({
                "family_id": row["id"],
                "code": row["code"],
                "source_input": row["input"],
                "source_output": row["output"],
                "split": split,
                "case_domains": cases,
            })
    finally:
        signal.signal(signal.SIGALRM, old_handler)

    if args.main_output:
        try:
            main_datasets = select_main_datasets(selected)
        except ValueError as error:
            parser.error(str(error))
        write_jsonl(args.main_output, main_datasets)
        for dataset in ("A", "B"):
            group = [row for row in main_datasets if row["dataset"] == dataset]
            print(f"CRUXEval-O-{dataset}: {len(group)} functions, "
                  f"{sum(len(row['case_domains']) for row in group)} cases")
    write_jsonl(args.output, selected)
    families = Counter(row["split"] for row in selected)
    cases = Counter()
    for row in selected:
        cases[row["split"]] += len(row["case_domains"])
    for split in ("development", "test"):
        print(f"{split}: {families[split]} functions, {cases[split]} two-hidden-input cases")


if __name__ == "__main__":
    main()

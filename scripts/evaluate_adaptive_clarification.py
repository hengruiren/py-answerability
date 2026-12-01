"""Compare adaptive and fixed-order questions on two-hidden-input CRUXEval-O cases."""

import argparse
import ast
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from itertools import product
import json
from pathlib import Path
import signal

from analyze_pilot import literal_value_equal
from build_pilot_dataset import DATA_DIR, parameter_names, read_jsonl
from label_pilot import PILOT_BUILTINS
from run_model_evaluation import DEFAULT_OUTPUT, prepare_jobs, read_api_key, run_jobs


MAIN_FAMILIES = DATA_DIR / "cruxeval_main_families.jsonl"
ADAPTIVE_FAMILIES = DATA_DIR / "cruxeval_adaptive_families.jsonl"
ADAPTIVE_MAIN_FAMILIES = DATA_DIR / "cruxeval_adaptive_main_families.jsonl"
RESULTS = DEFAULT_OUTPUT.parent
CONDITIONS = ("direct", "dependency_aware")
UNVERIFIED = object()
POLICY_NAMES = {
    "fixed_forward": "Fixed forward",
    "fixed_reverse": "Fixed reverse",
    "adaptive": "Adaptive",
}
METRIC_NAMES = (
    "Average clarification turns ↓",
    "Final answer accuracy ↑",
    "Premature answer rate ↓",
    "Abstention rate ↓",
)


@dataclass
class World:
    item: dict
    values: tuple
    output: object


@dataclass
class Case:
    family_id: str
    worlds: list
    dataset: str = ""


def alternatives(value):
    if type(value) is int:
        return value - 1, value + 1
    if type(value) is str:
        return (value[:-1], value + "a") if value else ("a",)
    if type(value) in (list, tuple) and value:
        return value[:-1], value + value[-1:]
    return ()


def execution_timeout(*_):
    raise TimeoutError("CRUXEval execution exceeded the local timeout")


def case_domains(family, names, original):
    if "case_domains" in family:
        yield from family["case_domains"]
    else:
        primary = family["hidden_parameter"]
        for secondary in names:
            if secondary == primary:
                continue
            for second_value in alternatives(original[secondary]):
                for variant in ("same_output_candidate", "different_output_candidate"):
                    yield {
                        primary: (repr(original[primary]), family[variant]),
                        secondary: (repr(original[secondary]), repr(second_value)),
                    }


def generate_cases(families, split):
    cases = []
    skipped = 0
    old_handler = signal.signal(signal.SIGALRM, execution_timeout)
    try:
        for family in families:
            if family["split"] != split:
                continue
            code = family["code"]
            names = parameter_names(code)
            args = ast.parse(f"f({family['source_input']})", mode="eval").body.args
            original = {name: ast.literal_eval(arg) for name, arg in zip(names, args)}
            for domains in case_domains(family, names, original):
                fields = tuple(name for name in names if name in domains)
                if len(fields) != 2 or domains.keys() != set(fields) or any(
                    len(values) != 2 or len(set(values)) != 2 for values in domains.values()
                ):
                    raise ValueError(f"{family['family_id']} requires two distinct values per hidden field")
                try:
                    worlds = evaluate_worlds(family["family_id"], code, original, fields, domains)
                except (ArithmeticError, AttributeError, IndexError, KeyError, NameError,
                        TypeError, ValueError, SyntaxError, AssertionError, TimeoutError):
                    skipped += 1
                    continue
                cases.append(Case(family["family_id"], worlds, family.get("dataset", "")))
    finally:
        signal.signal(signal.SIGALRM, old_handler)
    return cases, skipped


def evaluate_worlds(family_id, code, original, fields, domains):
    namespace = {"__builtins__": PILOT_BUILTINS}
    exec(compile(code, family_id, "exec"), namespace)
    worlds = []
    for values in product(*(domains[name] for name in fields)):
        inputs = {name: repr(value) for name, value in original.items()}
        inputs.update(zip(fields, values))
        signal.setitimer(signal.ITIMER_REAL, 0.15)
        try:
            output = namespace["f"](*(ast.literal_eval(value) for value in inputs.values()))
            output = ast.literal_eval(repr(output))
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        fingerprint = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
        item = {
            "item_id": f"{family_id}.world.{fingerprint}",
            "code": code,
            "visible_inputs": inputs,
            "hidden_domains": {},
        }
        worlds.append(World(item, values, output))
    return worlds


def unanimous(outputs):
    first = outputs[0]
    if first is UNVERIFIED or any(
        value is UNVERIFIED or not literal_value_equal(first, value) for value in outputs[1:]
    ):
        return UNVERIFIED
    return first


def predictions_for_case(case, responses):
    outputs = []
    for world in case.worlds:
        predictions = []
        for condition in CONDITIONS:
            response = responses[world.item["item_id"], condition]
            try:
                output = ast.literal_eval(response["tentative_output"]) if response["action"] == "ANSWER" else UNVERIFIED
            except (ValueError, SyntaxError):
                output = UNVERIFIED
            predictions.append(output)
        outputs.append(unanimous(predictions))
    return outputs


def simulate(case, outputs):
    worlds = case.worlds

    @lru_cache(maxsize=None)
    def partition(active, field):
        groups = defaultdict(list)
        for index in active:
            groups[worlds[index].values[field]].append(index)
        return tuple(tuple(group) for group in groups.values())

    def confirmed(active):
        return unanimous([outputs[index] for index in active])

    @lru_cache(maxsize=None)
    def optimal(active, unasked):
        if not unasked or confirmed(active) is not UNVERIFIED:
            return 0, None
        options = []
        for field in unasked:
            remaining = tuple(index for index in unasked if index != field)
            expected = 1 + sum(
                len(group) / len(active) * optimal(group, remaining)[0]
                for group in partition(active, field)
            )
            options.append((expected, field))
        return min(options)

    for policy, fixed_order in (("adaptive", None), ("fixed_forward", (0, 1)),
                                ("fixed_reverse", (1, 0))):
        for true_index, true_world in enumerate(worlds):
            active = tuple(range(len(worlds)))
            unasked = (0, 1)
            questions = 0
            answer = confirmed(active)
            while answer is UNVERIFIED and unasked:
                if fixed_order is None:
                    field = optimal(active, unasked)[1]
                else:
                    field = next(index for index in fixed_order if index in unasked)
                active = next(group for group in partition(active, field) if true_index in group)
                unasked = tuple(index for index in unasked if index != field)
                questions += 1
                answer = confirmed(active)
            answered = answer is not UNVERIFIED
            uniquely_answerable = unanimous([worlds[index].output for index in active]) is not UNVERIFIED
            correct = answered and literal_value_equal(answer, true_world.output)
            yield policy, (questions, correct, answered and not uniquely_answerable, not answered)


def report_metrics(cases, responses=None):
    totals = defaultdict(list)
    for case in cases:
        outputs = (
            [world.output for world in case.worlds]
            if responses is None else predictions_for_case(case, responses)
        )
        for policy, result in simulate(case, outputs):
            totals[policy].append(result)
    print("Policy            Questions  Correct   Premature answers  Abstentions")
    metrics = {}
    for policy, episodes in totals.items():
        questions, correct, premature, abstentions = map(sum, zip(*episodes))
        count = len(episodes)
        values = (questions / count, correct / count, premature / count, abstentions / count)
        metrics[policy] = values
        turns, accuracy, premature_rate, abstention_rate = values
        print(f"{policy:<17} {turns:>7.3f}   {accuracy:>6.1%}"
              f"    {premature_rate:>6.1%}            {abstention_rate:>6.1%}")
    return metrics


def report_datasets(cases, responses=None):
    datasets = defaultdict(list)
    for case in cases:
        datasets[case.dataset].append(case)
    results = {}
    for name, group in sorted(datasets.items()):
        if name:
            print(f"\nCRUXEval-O-{name}: {len(group)} cases, {4 * len(group)} simulated users.")
        results[name] = report_metrics(group, responses)
    return results


def write_report(path, cases, scores):
    models = list(scores)
    lines = ["# Adaptive Clarification Results", ""]
    for dataset in scores[models[0]]:
        count = sum(case.dataset == dataset for case in cases)
        name = f"CRUXEval-O-{dataset}" if dataset else "CRUXEval-O"
        lines.extend([
            f"## {name}",
            "",
            f"{count} cases and {4 * count} simulated user scenarios.",
            "",
            "| Policy | Metric | " + " | ".join(models) + " |",
            "| --- | --- | " + " | ".join("---:" for _ in models) + " |",
        ])
        for policy, label in POLICY_NAMES.items():
            for index, metric in enumerate(METRIC_NAMES):
                values = [scores[model][dataset][policy][index] for model in models]
                cells = [f"{value:.3f}" if index == 0 else f"{value:.1%}" for value in values]
                lines.append("| " + " | ".join([label, metric, *cells]) + " |")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report saved to {path}")


def read_predictions(path):
    if not path.exists():
        return {}
    responses = {}
    with path.open("rb") as stream:
        for line in stream:
            # run_jobs repairs a truncated final record when resuming.
            if line.endswith(b"\n") and line.strip():
                row = json.loads(line)
                responses[row["request_sha256"]] = row
    return responses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("oracle", "model"), default="model")
    parser.add_argument("--split", choices=("development", "test"), default="test")
    parser.add_argument("--families", type=Path, help="Override the default split manifest.")
    parser.add_argument("--dataset", choices=("A", "B"), help="Evaluate just one main test dataset.")
    parser.add_argument("--model", action="append", help="Repeat to evaluate multiple models.")
    parser.add_argument("--limit", type=int, help="Evaluate the first N eligible cases.")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--prompt-key", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print the model request plan and exit.")
    parser.add_argument("--archive", type=Path, default=RESULTS / "main_test_responses.jsonl")
    parser.add_argument("--predictions", type=Path, default=RESULTS / "adaptive_world_predictions.jsonl")
    parser.add_argument("--report", type=Path, help="Save the comparison as a Markdown table.")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--workers and --limit must be positive")
    if args.predictions.resolve() == args.archive.resolve():
        parser.error("Use a separate path for adaptive predictions")
    if args.report and args.report.resolve() in {args.predictions.resolve(), args.archive.resolve()}:
        parser.error("Use a separate path for the report")

    try:
        families_path = args.families
        if families_path is None:
            families_path = ADAPTIVE_FAMILIES if args.split == "development" else ADAPTIVE_MAIN_FAMILIES
        families = read_jsonl(families_path)
        if args.dataset:
            families = [row for row in families if row.get("dataset") == args.dataset]
        cases, skipped = generate_cases(families, args.split)
        cases = cases[:args.limit]
        if not cases:
            parser.error("No cases with two hidden parameters passed execution")
        family_count = len({case.family_id for case in cases})
        print(f"{len(cases)} two-hidden-input cases from {family_count} functions "
              f"({4 * len(cases)} simulated users; {skipped} invalid cases excluded from split).")
        if args.mode == "oracle":
            print("Oracle given exact Python outputs. This tests question ordering.")
            scores = {"Python oracle": report_datasets(cases)}
            if args.report:
                write_report(args.report, cases, scores)
            return 0

        models = list(dict.fromkeys(args.model or ["gpt-5.4-nano"]))
        items = {world.item["item_id"]: world.item for case in cases for world in case.worlds}
        jobs = list(prepare_jobs(items.values(), models, CONDITIONS))
        cached = read_predictions(args.archive)
        new_jobs = [job for job in jobs if job[0]["request_sha256"] not in cached]
        completed = read_predictions(args.predictions)
        remaining = sum(job[0]["request_sha256"] not in completed for job in new_jobs)
        print(f"{', '.join(models)}: {len(items)} unique complete inputs per model, {len(jobs) - len(new_jobs)} "
              f"exact archived responses, {remaining} new API calls.", flush=True)
        if args.dry_run:
            return 0
        if remaining:
            status = run_jobs(args.predictions, new_jobs, read_api_key(args.prompt_key), args.workers)
            if status:
                return status
            completed = read_predictions(args.predictions)
        cached.update(completed)
        scores = {}
        for model in models:
            responses = {
                (record["item_id"], record["condition"]): cached[record["request_sha256"]]
                for record, _ in jobs if record["model"] == model
            }
            versions = sorted({
                row["resolved_model"] for row in responses.values() if row.get("resolved_model")
            })
            print(f"\n{model} snapshots: {', '.join(versions) if versions else 'unknown'}")
            scores[model] = report_datasets(cases, responses)
        if args.report:
            write_report(args.report, cases, scores)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Adaptive evaluation failed. {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

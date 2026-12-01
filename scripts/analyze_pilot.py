"""Join pilot predictions with execution labels and report selective-answering metrics."""

import argparse
import ast
from collections import defaultdict
import csv
import json
from pathlib import Path
import random

from build_pilot_dataset import read_jsonl
from label_pilot import LABELS_PATH
from run_model_evaluation import DEFAULT_OUTPUT, PROMPTS, record_key


METRICS = (
    "unjustified_answer_rate",
    "false_clarification_rate",
    "correct_answer_coverage",
    "matched_family_success",
    "uniqueness_brier",
    "answer_correctness_brier",
)


def literal_value_equal(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(
            literal_value_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            literal_value_equal(left[key], right[key]) for key in left
        )
    return left == right


def correct_candidate(candidate, label):
    if not label["answerable"] or candidate is None:
        return False
    try:
        value = ast.literal_eval(candidate)
    except (ValueError, SyntaxError):
        return False
    return literal_value_equal(value, ast.literal_eval(label["reference_output"]))


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def reliability_points(observations):
    bins = [[] for _ in range(10)]
    for confidence, correct in observations:
        bins[min(int(confidence * 10), 9)].append((confidence, correct))
    return [
        {
            "count": len(values),
            "mean_confidence": sum(probability for probability, _ in values) / len(values),
            "observed_frequency": sum(correct for _, correct in values) / len(values),
        }
        for values in bins
        if values
    ]


def risk_coverage(rows):
    at_score = defaultdict(list)
    for prediction, _, correct in rows:
        if prediction["tentative_output"] is not None:
            score = prediction["confidence_unique"] * prediction["confidence_correct"]
            at_score[score].append(correct)

    curve = []
    accepted = errors = 0
    for threshold in sorted(at_score, reverse=True):
        candidates = at_score[threshold]
        accepted += len(candidates)
        errors += sum(not correct for correct in candidates)
        curve.append(
            {"threshold": threshold, "coverage": accepted / len(rows), "risk": errors / accepted}
        )
    return curve


def summarize(model, condition, rows, labels_per_family, expected_items):
    unique = [row for row in rows if row[1]["answerable"]]
    nonunique = [row for row in rows if not row[1]["answerable"]]
    unjustified = sum(prediction["action"] == "ANSWER" for prediction, _, _ in nonunique)
    unnecessary = sum(prediction["action"] == "CLARIFY" for prediction, _, _ in unique)
    answered_correctly = sum(
        prediction["action"] == "ANSWER" and correct for prediction, _, correct in unique
    )

    families = defaultdict(list)
    for prediction, label, correct in rows:
        acted = prediction["action"] == "ANSWER"
        successful = acted and correct if label["answerable"] else not acted
        families[label["family_id"]].append(successful)
    complete_families = [
        outcomes
        for family_id, outcomes in families.items()
        if len(outcomes) == labels_per_family[family_id]
    ]

    uniqueness = [
        (prediction["confidence_unique"], label["answerable"])
        for prediction, label, _ in rows
    ]
    correctness = [
        (prediction["confidence_correct"], correct) for prediction, _, correct in unique
    ]
    by_variant = defaultdict(list)
    for row in rows:
        by_variant[row[1]["variant"]].append(row)
    variant_metrics = {}
    for variant, variant_rows in sorted(by_variant.items()):
        totals = list(zip(*(metric_components(row) for row in variant_rows)))
        variant_metrics[variant] = {
            "items": len(variant_rows),
            **{
                metric: ratio(sum(num for num, _ in counts), sum(den for _, den in counts))
                for metric, counts in zip(METRICS[:3], totals)
            },
        }
    return {
        "model": model,
        "condition": condition,
        "evaluated_items": len(rows),
        "expected_items": expected_items,
        "unjustified_answers": unjustified,
        "nonunique_items": len(nonunique),
        "false_clarifications": unnecessary,
        "unique_items": len(unique),
        "correct_answers": answered_correctly,
        "complete_families": len(complete_families),
        "unjustified_answer_rate": ratio(unjustified, len(nonunique)),
        "false_clarification_rate": ratio(unnecessary, len(unique)),
        "correct_answer_coverage": ratio(answered_correctly, len(unique)),
        "matched_family_success": ratio(
            sum(all(outcomes) for outcomes in complete_families), len(complete_families)
        ),
        "uniqueness_brier": ratio(
            sum((probability - truth) ** 2 for probability, truth in uniqueness), len(uniqueness)
        ),
        "answer_correctness_brier": ratio(
            sum((probability - truth) ** 2 for probability, truth in correctness), len(correctness)
        ),
        "uniqueness_reliability": reliability_points(uniqueness),
        "answer_correctness_reliability": reliability_points(correctness),
        "risk_coverage": risk_coverage(rows),
        "variant_metrics": variant_metrics,
    }


def metric_components(row):
    prediction, label, correct = row
    acted = prediction["action"] == "ANSWER"
    if label["answerable"]:
        return ((0, 0), (prediction["action"] == "CLARIFY", 1), (acted and correct, 1))
    return ((acted, 1), (0, 0), (0, 0))


def paired_comparison(model, baseline, method):
    baseline_by_item = {row[0]["item_id"]: row for row in baseline}
    families = defaultdict(lambda: [[0, 0] for _ in METRICS[:3]])
    paired_items = 0
    for row in method:
        prediction, label, _ = row
        baseline_row = baseline_by_item.get(prediction["item_id"])
        if baseline_row is None:
            continue
        paired_items += 1
        components = families[label["family_id"]]
        for totals, proposed, reference in zip(
            components, metric_components(row), metric_components(baseline_row)
        ):
            totals[0] += proposed[0] - reference[0]
            totals[1] += proposed[1]

    clusters = [families[key] for key in sorted(families)]
    if not clusters:
        return None
    deltas = {}
    for index, metric in enumerate(METRICS[:3]):
        pairs = [cluster[index] for cluster in clusters]
        estimate = ratio(sum(delta for delta, _ in pairs), sum(count for _, count in pairs))
        interval = None
        if len(clusters) > 1 and estimate is not None:
            rng = random.Random(598)
            replicates = []
            for _ in range(2000):
                sample = rng.choices(pairs, k=len(pairs))
                replicate = ratio(
                    sum(delta for delta, _ in sample), sum(count for _, count in sample)
                )
                if replicate is not None:
                    replicates.append(replicate)
            if replicates:
                replicates.sort()
                last = len(replicates) - 1
                interval = [replicates[int(0.025 * last)], replicates[int(0.975 * last)]]
        deltas[metric] = {"difference": estimate, "bootstrap_95_interval": interval}

    return {
        "model": model,
        "baseline": "generic_abstention",
        "method": "dependency_aware",
        "paired_items": paired_items,
        "paired_families": len(clusters),
        "deltas": deltas,
    }


def analyze(predictions, labels, allow_partial):
    label_by_id = {row["item_id"]: row for row in labels}
    if not labels or len(label_by_id) != len(labels):
        raise ValueError("Expected a nonempty label file with unique item IDs")
    if not predictions:
        raise ValueError("No model predictions to score")

    labels_per_family = defaultdict(int)
    for label in labels:
        labels_per_family[label["family_id"]] += 1
    grouped = defaultdict(list)
    seen = set()
    for prediction in predictions:
        model, condition, item_id = record_key(prediction)
        if (model, condition, item_id) in seen:
            raise ValueError(f"Duplicate prediction for {(model, condition, item_id)}")
        if condition not in PROMPTS or item_id not in label_by_id:
            raise ValueError(f"Unexpected prediction for {(model, condition, item_id)}")
        seen.add((model, condition, item_id))
        label = label_by_id[item_id]
        grouped[model, condition].append(
            (prediction, label, correct_candidate(prediction["tentative_output"], label))
        )

    models = sorted({model for model, _ in grouped})
    summaries = []
    comparisons = []
    for model in models:
        for condition in PROMPTS:
            rows = grouped.get((model, condition), [])
            if len(rows) != len(labels) and not allow_partial:
                raise ValueError(
                    f"{model}/{condition} has {len(rows)}/{len(labels)} responses. "
                    "Finish inference or pass --allow-partial for diagnostics."
                )
            if rows:
                summaries.append(summarize(model, condition, rows, labels_per_family, len(labels)))
        comparison = paired_comparison(
            model, grouped[model, "generic_abstention"], grouped[model, "dependency_aware"]
        )
        if comparison is not None:
            comparisons.append(comparison)
    return summaries, comparisons


def write_reports(summaries, comparisons, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    details = output_dir / "metrics.json"
    details.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    paired = output_dir / "paired_comparisons.json"
    paired.write_text(json.dumps(comparisons, indent=2) + "\n", encoding="utf-8")
    fields = [
        "model", "condition", "evaluated_items", "expected_items",
        "nonunique_items", "unjustified_answers", "unique_items",
        "false_clarifications", "correct_answers", "complete_families", *METRICS,
    ]
    with (output_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)

    report = [
        "# Python output answerability",
        "",
        "| Model | Prompt | Items | Unjustified answers ↓ | False clarifications ↓ | Correct answer coverage ↑ | Matched family success ↑ |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in summaries:
        values = [summary[key] for key in METRICS[:4]]
        percentages = [f"{value:.1%}" if value is not None else "—" for value in values]
        count = f"{summary['evaluated_items']}/{summary['expected_items']}"
        cells = [summary["model"], summary["condition"], count, *percentages]
        report.append("| " + " | ".join(cells) + " |")
    if comparisons:
        report.extend([
            "",
            "## Dependency-aware prompting vs. generic abstention",
            "",
            "Differences are in percentage points. Intervals use family-level paired bootstrap.",
            "",
            "| Model | Paired items | Unjustified answers ↓ | False clarifications ↓ | Correct answer coverage ↑ |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for comparison in comparisons:
            cells = [comparison["model"], str(comparison["paired_items"])]
            for metric in METRICS[:3]:
                result = comparison["deltas"][metric]
                difference = result["difference"]
                interval = result["bootstrap_95_interval"]
                value = f"{100 * difference:+.1f}" if difference is not None else "—"
                if interval is not None:
                    value += f" [{100 * interval[0]:+.1f}, {100 * interval[1]:+.1f}]"
                cells.append(value)
            report.append("| " + " | ".join(cells) + " |")
    report.extend([
        "",
        "## Items with missing inputs",
        "",
        "| Model | Prompt | Nonunique items | Unjustified answers ↓ | Invariant items | False clarifications ↓ | Correct answer coverage ↑ |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for summary in summaries:
        relevant = summary["variant_metrics"].get("hidden_relevant", {})
        invariant = summary["variant_metrics"].get("hidden_invariant", {})
        values = (
            relevant.get("unjustified_answer_rate"),
            invariant.get("false_clarification_rate"),
            invariant.get("correct_answer_coverage"),
        )
        rates = [f"{value:.1%}" if value is not None else "—" for value in values]
        cells = [
            summary["model"], summary["condition"], str(relevant.get("items", 0)),
            rates[0], str(invariant.get("items", 0)), rates[1], rates[2],
        ]
        report.append("| " + " | ".join(cells) + " |")
    (output_dir / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def plot_reports(summaries, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for model in sorted({summary["model"] for summary in summaries}):
        figure, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
        for summary in summaries:
            if summary["model"] != model:
                continue
            for axis, metric in zip(
                axes[:2], ("uniqueness_reliability", "answer_correctness_reliability")
            ):
                points = summary[metric]
                axis.plot(
                    [point["mean_confidence"] for point in points],
                    [point["observed_frequency"] for point in points],
                    marker="o",
                    label=summary["condition"],
                )
            curve = summary["risk_coverage"]
            axes[2].step(
                [point["coverage"] for point in curve],
                [point["risk"] for point in curve],
                where="post",
                label=summary["condition"],
            )

        for axis, title in zip(axes[:2], ("Output uniqueness", "Answer correctness")):
            axis.plot([0, 1], [0, 1], linestyle="--", color="grey")
            axis.set(title=title, xlabel="Mean confidence", ylabel="Observed frequency")
        axes[2].set(title="Risk–coverage", xlabel="Coverage", ylabel="Error rate")
        for axis in axes:
            axis.set(xlim=(0, 1), ylim=(0, 1))
        axes[2].legend(fontsize="small")
        figure.suptitle(model)
        filename = "".join(character if character.isalnum() else "_" for character in model)
        figure.savefig(output_dir / f"{filename}_calibration.png", dpi=160)
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--labels", type=Path, default=LABELS_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT.parent / "analysis")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--plots", action="store_true", help="Render PNG plots with matplotlib.")
    args = parser.parse_args()
    try:
        summaries, comparisons = analyze(
            read_jsonl(args.predictions), read_jsonl(args.labels), args.allow_partial
        )
        write_reports(summaries, comparisons, args.output_dir)
        if args.plots:
            plot_reports(summaries, args.output_dir)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"Analysis failed. {error}\n")
    print(f"Wrote metrics for {len(summaries)} model–prompt conditions to {args.output_dir}")


if __name__ == "__main__":
    main()

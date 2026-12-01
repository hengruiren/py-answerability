# CRUXEval-O Experiment

The main test split has 360 execution-labeled items from 90 function families. Use the separate 120-item development split to make experiment decisions before running the test split. Each model sees every item independently under direct prediction, generic abstention, and dependency-aware prompting.

## Main test run

Run the two commands from the repository root. With `--dry-run` appended to the first command, the runner previews the 2,160 API requests.

```sh
python3 scripts/run_model_evaluation.py --items data/main_test_items.jsonl \
  --output results/main_test_responses.jsonl --model gpt-5.4-mini --model gpt-5.4
python3 scripts/analyze_pilot.py --labels data/main_test_labels.jsonl \
  --predictions results/main_test_responses.jsonl --output-dir results/main_test_analysis
```

For a development run, use the corresponding `main_development` files and separate result paths.

## Run the 80-item pilot

Use Python 3.9 or newer on macOS or Linux. Set `OPENAI_API_KEY` in the environment or add `--prompt-key` to paste the full secret key into a hidden terminal prompt. Preview the request count with `--dry-run`.

```sh
python3 scripts/run_model_evaluation.py --model gpt-5.4-mini
python3 scripts/run_model_evaluation.py --model gpt-5.4
```

Each command plans 240 requests. The runner appends completed responses to `results/pilot_responses.jsonl` and resumes from that file on a subsequent run. Use a separate `--output` file for a different dataset or rerun with a modified prompt. Use `--limit 4` for a 12-request smoke test covering the four variants of the first family.

Each request contains only the function source, known inputs, and allowed values for the hidden inputs. Predictions include the action, tentative Python return value, any requested parameter, and separate confidence scores for output uniqueness and tentative answer correctness.

All conditions use the same structured output schema and low reasoning effort. The response log records the returned model identifier and a hash of each request, including its prompt and settings.

## Analyze results

Run the scorer after all three prompting conditions finish for a model.

```sh
python3 scripts/analyze_pilot.py
```

The report in `results/analysis/` includes these metrics.

| Metric | Denominator | What counts |
| --- | --- | --- |
| Unjustified-answer rate | Nonunique items | The model gives a definitive answer. |
| False clarification rate | Unique items | The model requests clarification. |
| Correct answer coverage | Unique items | The model gives the correct definitive answer. |
| Matched-family success | Fully evaluated families | The model answers all unique variants correctly and withholds on the nonunique variant. |

The report compares dependency-aware prompting with generic abstention within each model on the same items. It gives percentage-point differences with paired 95% bootstrap intervals resampled by program family. A second table shows performance on the two variants with missing inputs, including how often the model answers correctly when the hidden input leaves the return value unchanged. The CSV includes the counts behind the overall rates. The JSON also records Brier scores and binned calibration for both confidence signals. Answer-correctness calibration uses only objectively unique items and includes tentative outputs even when the model withholds. Risk–coverage ranks tentative outputs by the product of the two confidences and treats any accepted prediction on a nonunique item as invalid.

Use `--allow-partial` for diagnostics if some predictions are missing. With matplotlib installed, add `--plots` to render the calibration and risk–coverage curves as PNGs.

## Two-hidden-input clarification

```sh
python3 scripts/evaluate_adaptive_clarification.py --mode oracle
python3 scripts/evaluate_adaptive_clarification.py --prompt-key \
  --model gpt-5.4-nano --model gpt-5.4-mini \
  --report results/adaptive_main_analysis/report.md
```

The main test evaluates CRUXEval-O-A and CRUXEval-O-B separately. Each dataset has 200 cases from 100 functions and 800 simulated user scenarios. The model command saves side-by-side tables for Nano and Mini. Pass `--dataset A` or `--dataset B` to run one dataset. The oracle run uses Python outputs to isolate question ordering. Each model run uses independent direct and dependency-aware predictions for every fully specified candidate input. The three question-order policies use the same forecasts and simulated user answers within a model. Forecast disagreement leaves a candidate unverified.

The main comparison records average clarification turns, final accuracy, premature-answer rate, and abstention rate. A premature answer is a reply given while the remaining candidates have different Python outputs. Final accuracy uses all simulated scenarios as its denominator.

Exact matches in the main response log are reused. New responses are saved to `results/adaptive_world_predictions.jsonl`. Use `--dry-run` to preview remaining API calls, and omit `--limit` for the full split.

To reproduce the original 10-case Nano pilot, run `python3 scripts/evaluate_adaptive_clarification.py --families data/cruxeval_main_families.jsonl --limit 10`.

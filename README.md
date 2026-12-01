# Python Output Answerability

**CS598 Project · Calibration, Uncertainty, and Abstention**

The single-hidden-input benchmark contains 480 items from 120 source functions, with 120 development items and 360 test items. The main two-hidden-input experiment uses two 200-case test datasets. See the [dataset](data/README.md) and [experiment instructions](scripts/README.md).

Given a Python function, known inputs, and candidate values for missing inputs, the system predicts all candidate returns and chooses which input to clarify first.

## Method

The model makes two independent predictions for each fully specified candidate input, one with the direct prompt and one with the dependency-aware prompt. A candidate output is confirmed when both responses choose to answer and return the same parsed Python value. The system answers when every remaining candidate has the same confirmed result. Otherwise, it compares the expected total number of questions for each unasked input, assuming equal probability for each remaining candidate combination.

```mermaid
flowchart TD
    A["Function, known inputs, and candidate values"] --> B["Enumerate complete input combinations"]
    B --> C["Predict each return value twice and confirm agreement"]
    C --> D{"All remaining outputs confirmed and identical?"}
    D -->|"Yes"| E["Return the predicted value"]
    D -->|"No"| F{"Any inputs left to ask about?"}
    F -->|"Yes"| G["Ask the input with the lowest expected total turns"]
    G --> H["Keep candidates consistent with the reply"]
    H --> D
    F -->|"No"| I["Abstain"]
```

The main two-hidden-input experiment uses CRUXEval-O-A and CRUXEval-O-B. Each dataset contains 200 cases from 100 distinct functions, with four simulated user assignments per case. No source function appears in both datasets. We evaluate GPT-5.4 nano and GPT-5.4 mini. Within each model, adaptive selection and the two fixed orders share the same predictions and simulated replies. We measure average clarification turns, final answer accuracy, premature answers, and abstentions. See the [run instructions](scripts/README.md#two-hidden-input-clarification).

## Dataset

The benchmark will contain about 120 program families with four matched variants each, for about 480 items. Programs will cover arithmetic, conditionals, bounded loops, list operations, configuration flags, and initial state.

| Variant | Inputs for `print(x + 1)` | Possible outputs |
| --- | --- | --- |
| Complete information | `x = 1`, `y = 0` | `2` |
| Relevant input hidden | `x ∈ {1, 2}`, `y = 0` | `2` or `3` |
| Irrelevant input hidden | `x = 1`, `y ∈ {0, 1}` | `2` |
| Alternative value revealed | `x = 2`, `y = 0` | `3` |

The dataset will also include semantic invariance cases. For example, `print(x ** 2)` uses `x` but always prints `1` when the hidden value is either `-1` or `1`.

## Ground Truth

For each item, we will execute the program under every allowed combination of hidden inputs in a fixed Python environment. An item is uniquely answerable when every execution yields the same output. Otherwise, we will save two input assignments that produce different outputs.

We will use 30 families for development and 90 for held-out evaluation. Matched variants and closely related templates will stay in the same split.

## Single-Hidden-Input Experiment

We evaluated GPT-5.4, GPT-5.4 mini, and GPT-5.4 nano under three prompting conditions.

| Prompting condition | What the prompt asks the model to do |
| --- | --- |
| Direct prompting | Predict the output and report confidence. |
| Generic abstention | Clarify or abstain when the available information is insufficient. |
| Dependency-aware prompting | Check whether changing a hidden input within its allowed domain can change the output. |

Each response will record an action (`ANSWER`, `CLARIFY`, or `ABSTAIN`), a tentative output, confidence that the output is unique, confidence that the tentative output is correct, and the requested input when the model asks for clarification. We will collect the tentative output even when the model chooses to clarify or abstain. We will evaluate answer-correctness confidence only on items with objectively unique outputs.

The primary metrics are the unjustified-answer rate on nonunique items, correct-answer coverage on unique items, the false clarification rate on unique items, and success across all variants of a matched family. Brier scores, reliability diagrams, and risk–coverage curves characterize the confidence signals.

## Workstreams

| Branch | Scope |
| --- | --- |
| `dataset` | Create Python program families, matched variants, and the development and test splits. |
| `ground-truth` | Enumerate hidden inputs, execute programs, and generate labels and counterexamples. |
| `model-evaluation` | Run model prompts and collect structured responses. |
| `metrics-analysis` | Score responses, assess calibration, and produce plots and the results summary. |

The project will deliver an execution-verified dataset, a reproducible evaluation pipeline, and an analysis of when models answer without sufficient evidence or ask for information they do not need.

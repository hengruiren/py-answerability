# Python Output Answerability

**CS598 Project · Calibration, Uncertainty, and Abstention**

Can a language model tell whether missing information changes a Python program's output? Given a short program, its known inputs, and the allowed values for any hidden inputs, a model must decide whether the output is uniquely determined. It can then answer, ask for a specific missing input, or abstain.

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

## Model Evaluation

We will run two instruction-tuned models under five prompting conditions. The experiments use model inference only.

| Prompting condition | What the prompt asks the model to do |
| --- | --- |
| Direct prompting | Predict the output and report confidence. |
| Brief reasoning | Give a short explanation before predicting the output. |
| Generic abstention | Clarify or abstain when the available information is insufficient. |
| Fact and Reflection | Identify the supplied facts and assess whether they support an answer. |
| Dependency-aware prompting | Check whether changing a hidden input within its allowed domain can change the output. |

Each response will record an action (`ANSWER`, `CLARIFY`, or `ABSTAIN`), a tentative output, confidence that the output is unique, confidence that the tentative output is correct, and the requested input when the model asks for clarification. We will collect the tentative output even when the model chooses to clarify or abstain. We will evaluate answer-correctness confidence only on items with objectively unique outputs.

The primary metrics will be the unjustified-answer rate on nonunique items, correct-answer coverage on unique items, the false clarification rate on unique items, and success across all variants of a matched family. We will compare the two confidence signals with Brier scores and reliability diagrams and show the risk–coverage tradeoff. If time permits, a follow-up experiment will check whether the model asks for the right input and answers correctly once that input is supplied.

## Workstreams

| Branch | Scope |
| --- | --- |
| `dataset` | Create Python program families, matched variants, and the development and test splits. |
| `ground-truth` | Enumerate hidden inputs, execute programs, and generate labels and counterexamples. |
| `model-evaluation` | Implement the five prompts, call the model APIs, and collect structured responses. |
| `metrics-analysis` | Score responses, assess calibration, and produce plots and the results summary. |

The project will deliver an execution-verified dataset, a reproducible evaluation pipeline, and an analysis of when models answer without sufficient evidence or ask for information they do not need.

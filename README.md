# Tool routing regret

Choose a model for each tool request when confidence, price and answer length vary. A cheaper token can still buy an expensive response. A capable specialist can still fail on an ambiguous request. This offline experiment learns when to return for clarification, chooses a model when the request looks solvable and audits the price of each successful choice.

## Quickstart

Use Python 3.12 from the project root. The demo reads a local trace and requires no third-party packages, credentials or network. It never executes a tool request.

```sh
python -m routing
python -m routing --json
python -m routing --budget 0.0005 --min-recall 0.55
python -m unittest discover -s tests -v
```

The included **synthetic** test split has 12 catalog and calendar requests. Thresholds learned from a separate selection split are R = 0.05 and A = 0.25. These values describe the small example only.

| Policy | Correct answers | Correct routing | Decisive accuracy | Mean USD per request |
|---|---:|---:|---:|---:|
| Adaptive | 8/12 | 11/12 | 7/8 | 0.0007327 |
| Always expert | 7/12 | 7/12 | 6/8 | 0.0020000 |
| Always swift | 4/12 | 4/12 | 3/8 | 0.0003750 |
| Always wordy | 5/12 | 5/12 | 4/8 | 0.0007000 |

The policy abstains on all three requests that every candidate missed. It answers nine requests and makes one avoidable mistake. Request `t10` illustrates why the audit records an incorrect cheap answer as a miss. For `t12`, the correct answer cost $0.002330. Another correct model cost $0.002216, so the avoidable spend was $0.000114.

## Method

This is an independent implementation of the decision and evaluation stages of [Switchcraft, Microsoft Research](https://www.microsoft.com/en-us/research/project/switchcraft-model-routing-for-agentic-ai/). See [the paper, sections 3.3, 4.2 and Appendix H.6](https://arxiv.org/html/2605.07112v2). The experiment starts with synthetic encoder logits and binary correctness labels. Training the original encoder and judging live tool outputs are outside its scope.

```mermaid
flowchart TD
  A[Validate traces] --> B[Profile token costs]
  A --> C[Fit model probabilities]
  C --> D[Learn joint failure]
  B --> E[Select thresholds]
  D --> E
  E --> F[Route held-out logits]
  F --> G[Compare outcomes and cost]
  H[Held-out labels and usage] --> G
```

1. **Profile** each model by averaging its observed input and output token counts multiplied by their respective per-million rates and dividing by one million. These estimates are fixed before tuning.
2. **Calibrate** each raw logit with a fitted sigmoid of an affine function. A second logistic regression on the calibrated vector predicts the chance all models fail. Both estimators minimize mean binary cross entropy plus 0.005 times the squared slope norm. The intercept is free. Deterministic batch descent runs up to 800 iterations, stopping at a maximum absolute gradient of 1e-8. The step uses a curvature bound of 0.01 plus one quarter of the largest squared feature norm including the intercept. A constant target uses zero slopes and one pseudocount for each class. These numerical choices are local to this implementation.
3. **Select** R and A using all 441 pairs on a 0.05 grid from 0 to 1. Abstain when joint failure probability reaches A. Otherwise choose the lowest profiled price among candidates reaching R, preferring higher confidence then alphabetical order on ties. If none qualifies, choose highest confidence, then lower price, then alphabetical order.
4. **Constrain** mean profiled price to at most $0.0017 and the fraction of impossible cases caught to at least 55% by default. Optimize decisive accuracy, routing accuracy, answer accuracy and lower price, in that order. Prefer the first ascending pair for an exact tie. A zero budget permits abstaining on everything. The optional local extension `--min-coverage` imposes a service floor. For example, `--budget 0 --min-coverage 0.1` on the included data reports infeasibility.
5. **Evaluate** each policy on the same held-out requests. Answer accuracy counts every abstention as a failure. Routing accuracy also credits correct abstentions. Decisive cases have at least one right and one wrong candidate. Coverage measures the fraction dispatched. Caught measures abstention among impossible requests. Missing denominators appear as a dash or JSON null. The selection budget constrains estimates on selection data, so actual test spend can differ.

The hindsight oracle sees every realized cost and label. It selects the cheapest correct response, spending zero if all fail. Regret is the selected cost minus that oracle cost on **correct answers only**. The JSON audit also counts missed solvable requests and wasted calls on impossible requests separately.

## Bring a trace

Pass `--traces path/to/experiment.json`. The top-level `prices` object maps each model ID to input and output dollars per million tokens. Every record in `records` has a unique `id`, a `dataset`, a request string, a `split` and the same set of models. For each model supply an array in the order `[logit, input_tokens, output_tokens, correct]`. The last field is integer 0 or 1. All four splits must contain data. Selection requires both decisive and impossible cases. Model IDs are sorted before fitting. Request text is case-folded and whitespace-normalized when checking for split leakage.

See [the included data](routing/traces.json) for a complete example. The JSON report includes fitted coefficients, thresholds, fixed-model baselines, probabilities, decisions, profiled prices and observed costs. Recover the fitted models with `Calibration.from_dict(report["calibration"])`.

## Code map

| File | Responsibility |
|---|---|
| `routing/__init__.py` | Package entry and scope |
| `routing/data.py` | Parse and validate records, calculate observed prices, separate splits |
| `routing/traces.json` | Synthetic model rates and measurements |
| `routing/calibrate.py` | Fit and serialize independent calibrators and joint failure prediction |
| `routing/policy.py` | Estimate prices, dispatch, search thresholds and coordinate evaluation |
| `routing/metrics.py` | Compare with hindsight and score decisions against actual labels |
| `routing/__main__.py` | Command-line options and text or JSON reports |
| `tests/test_calibrate.py` | Numerical stability, constant classes and serialization |
| `tests/test_policy.py` | Price ordering, boundary decisions, tie breaks and feasibility |
| `tests/test_evaluation.py` | Input rejection, held-out isolation, regret and baseline comparisons |

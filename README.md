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

The included **synthetic** test split has 12 catalog and calendar requests. Thresholds learned from a separate selection split are $`R = 0.05`$ and $`A = 0.25`$. These values describe the small example only.

| Policy | Correct answers | Correct routing | Decisive accuracy | Mean USD per request |
|---|---:|---:|---:|---:|
| Adaptive | 8/12 | 11/12 | 7/8 | 0.0007327 |
| Always expert | 7/12 | 7/12 | 6/8 | 0.0020000 |
| Always swift | 4/12 | 4/12 | 3/8 | 0.0003750 |
| Always wordy | 5/12 | 5/12 | 4/8 | 0.0007000 |

The policy abstains on all three requests that every candidate missed. It answers nine requests and makes one avoidable mistake. Request `t10` illustrates why the audit records an incorrect cheap answer as a miss. For `t12`, the correct answer cost USD 0.002330. Another correct model cost USD 0.002216, so the avoidable spend was USD 0.000114.

## Method

This is an independent implementation of the decision and evaluation stages of [Switchcraft, Microsoft Research](https://www.microsoft.com/en-us/research/project/switchcraft-model-routing-for-agentic-ai/). See [the paper, sections 3.3, 4.2 and Appendix H.6](https://arxiv.org/html/2605.07112v2). The experiment starts with synthetic encoder logits and binary correctness labels. Training the original encoder and judging live tool outputs are outside its scope.

![The router learns costs and failure probabilities before selecting thresholds. Held-out labels are used only to score decisions.](docs/architecture.svg)

1. **Profile** each model by averaging its observed input and output token counts multiplied by their respective per-million rates and dividing by one million. These estimates are fixed before tuning.
2. **Calibrate** each raw logit with a fitted sigmoid of an affine function. A second logistic regression on the calibrated vector predicts the chance all models fail. Both estimators minimize mean binary cross entropy plus 0.005 times the squared slope norm. The intercept is free. Deterministic batch descent runs up to 800 iterations, stopping at a maximum absolute gradient of $`10^{-8}`$. The step uses a curvature bound of 0.01 plus one quarter of the largest squared feature norm including the intercept. A constant target uses zero slopes and one pseudocount for each class. These numerical choices are local to this implementation.
3. **Select** $`R`$ and $`A`$ using all 441 pairs on a 0.05 grid from 0 to 1. Abstain when joint failure probability reaches $`A`$. Otherwise choose the lowest profiled price among candidates reaching $`R`$, preferring higher confidence then alphabetical order on ties. If none qualifies, choose highest confidence, then lower price, then alphabetical order.
4. **Constrain** mean profiled price to at most USD 0.0017 and the fraction of impossible cases caught to at least 55% by default. Optimize decisive accuracy, routing accuracy, answer accuracy and lower price, in that order. Prefer the first ascending pair for an exact tie. A zero budget permits abstaining on everything. The optional local extension `--min-coverage` imposes a service floor. For example, `--budget 0 --min-coverage 0.1` on the included data reports infeasibility.
5. **Evaluate** each policy on the same held-out requests. Answer accuracy counts every abstention as a failure. Routing accuracy also credits correct abstentions. Decisive cases have at least one right and one wrong candidate. Coverage measures the fraction dispatched. Caught measures abstention among impossible requests. Missing denominators appear as a dash or JSON null. The selection budget constrains estimates on selection data, so actual test spend can differ.

The hindsight oracle sees every realized cost and label. It selects the cheapest correct response, spending zero if all fail. Regret is the selected cost minus that oracle cost on **correct answers only**. The JSON audit also counts missed solvable requests and wasted calls on impossible requests separately.

## Bring a trace

Pass `--traces path/to/experiment.json`. The top-level `prices` object maps each model ID to input and output dollars per million tokens. Every record in `records` has a unique `id`, a `dataset`, a request string, a `split` and the same set of models. For each model supply an array in the order `[logit, input_tokens, output_tokens, correct]`. The last field is integer 0 or 1. All four splits must contain data. Selection requires both decisive and impossible cases. Model IDs are sorted before fitting. Request text is case-folded and whitespace-normalized when checking for split leakage.

See [the included data](routing/traces.json) for a complete example. The JSON report includes fitted coefficients, thresholds, fixed-model baselines, probabilities, decisions, profiled prices and observed costs. Recover the fitted models with `Calibration.from_dict(report["calibration"])`.

## Practical Use Cases

Three standalone offline workflows under `use_cases/` apply `routing.data`, `routing.calibrate`, `routing.policy`, and `routing.metrics` to operational model-routing problems beyond the single-budget catalog fixture:

1. **Multi-Tier Support Budget & SLA Pareto Frontier Planner (`use_cases/budget_frontier_planner.py`)**: Sweeps five per-request USD budget tiers (`$0.00005` through `$0.00220`) under explicit abstention (`min_recall=0.70`) and coverage (`min_coverage=0.40`) floors across four customer-support models (`nano_fast`, `budget_verbose`, `mid_concise`, `frontier_specialist`). Uses `profile()`, `calibrate()`, `tune()`, `route()`, and `evaluate()` to expose two unit-price-vs-verbosity rank inversions (where `budget_verbose` has the lowest advertised `$/1M` rate yet higher realized cost than both `nano_fast` and `mid_concise`), report infeasible budget/SLA pairs explicitly, extract the deduplicated non-dominated Pareto frontier (`3` distinct operating points from `4` feasible tiers on default `seed=42`), and compare against fixed models and a symmetric 441-point unit-price raw-logit heuristic.
2. **Provider Rate-Card Shock & Confidence-Drift Recalibration Audit (`use_cases/pricing_and_drift_recalibration.py`)**: Models a DevOps incident-triage gateway hit simultaneously by a 4.5x vendor pricing/verbosity shock on `flash_ops` and post-checkpoint logit calibration drift. Serializes and restores the pre-shift policy via `Calibration.to_dict()` / `Calibration.from_dict()`, then compares three responses on identical post-shift held-out rows: keeping the `stale_policy` (`30.0%` routing accuracy, `8` preventable impossible calls), refreshing token profiles/thresholds only (`reprofile_only`, `67.5%` routing accuracy), and running full Switchcraft recalibration (`full_recalibration`, `97.5%` routing accuracy, `100.0%` impossible recall).
3. **Multi-Domain Shadow-Rollout Release Gate & Regret Audit (`use_cases/shadow_rollout_regret_audit.py`)**: Evaluates a shadow-mode router across three enterprise ERP tool domains (`inventory_sql`, `approval_workflow`, `compliance_check`) with heterogeneous per-model logit bias via `experiment()`, `route()`, and per-domain `evaluate()` slices. Verifies exact label-free replay and cross-slice accounting conservation, separates true hindsight regret on correct answers (`$0.0000148` mean correct regret) from solvable misses, projects `$259.82` saved per 100k requests (`70.1%` cost reduction vs. fixed `frontier_erp`), and compares apples-to-apples against a selection-tuned raw-logit shadow-gate baseline (`tuned_raw_logit_shadow_gate`, `77.8%` routing accuracy, `8` misses, `HOLD`) while Switchcraft passes all five release gates (`94.4%` routing accuracy, `2` misses, `PROMOTE`).

Run all three use cases offline (no credentials or third-party dependencies). Each module's `run_use_case()` also accepts custom JSON-schema traces via `trace_document` (or `pre_shift_document` / `post_shift_document` for drift recalibration):

```sh
python -m use_cases
python -m use_cases --json
python -m use_cases --only budget_frontier_planner --seed 42 --json
```

## Benchmarks

Measure wall-clock latency (`time.perf_counter()`), throughput, `gc.collect()`-stabilized isolated `tracemalloc` peak memory, `1x` vs. `2x` trace-volume scaling, and deterministic quality metrics against fair selection-tuned baselines with fixture generation and JSON parsing excluded from timed loops:

```sh
python -m benchmarks.bench_use_cases
python -m benchmarks.bench_use_cases --json
python -m benchmarks.bench_use_cases --runs 10 --seed 42 --scale-factor 2 --json
```

Measured locally with Python 3.13.9 on Windows (`--runs 6 --warmup 1 --seed 42 --scale-factor 2`, standard library only, deterministic `quality_metrics` invariant across `PYTHONHASHSEED`):

| Use case | Mean (ms) | P50 (ms) | P95 (ms) | Ops/s | Peak KB | 2x Scale Mean (ms) | Baseline & Quality Highlight |
|---|---:|---:|---:|---:|---:|---:|---|
| `budget_frontier_planner` | 211.12 | 207.70 | 222.75 | 4.74 | 326.91 | 413.97 | `unit_price_raw_logit_grid` (18.84 ms, 197.88 KB): 4 vs 2 feasible tiers; 20.0% lower cost at matched tiers; 100.0% best routing acc |
| `pricing_and_drift_recalibration` | 129.64 | 128.44 | 136.01 | 7.71 | 267.88 | 243.94 | `reprofile_only_stale_calibration` (46.80 ms, 69.88 KB): 97.5% vs 67.5% (reprofile-only) vs 30.0% (stale) routing acc; 8 impossible calls prevented |
| `shadow_rollout_regret_audit` | 127.51 | 127.80 | 130.32 | 7.84 | 293.81 | 253.93 | `tuned_raw_logit_shadow_gate` (32.43 ms, 90.12 KB): 94.4% (`PROMOTE`, 2 misses) vs 77.8% (`HOLD`, 8 misses); 70.1% spend cut vs fixed incumbent |

Timing values vary with hardware and CPU load; `quality_metrics` are deterministic for a fixed `--seed`. All three baselines run full 441-point selection-split grid tuning under the same budget, recall, and coverage constraints as Switchcraft, isolating the value of observed token-volume cost profiling, per-model Platt calibration, and the multivariate joint-failure abstention head. In `budget_frontier_planner`, Switchcraft calls unmodified `routing.policy.tune()` independently per budget tier whereas `unit_price_raw_logit_grid` caches its 441 selection evaluations once across tiers (a conservative timing asymmetry against Switchcraft). Default `scaled_2x` runs `min(runs, max(2, runs // 2))` warmed iterations (`--runs 10+` provides tighter tail percentiles).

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
| `use_cases/__init__.py` | Registry and runner API for the practical use cases |
| `use_cases/__main__.py` | CLI entrypoint supporting text and `--json` execution |
| `use_cases/_common.py` | Strict input validation, defensive copying, and raw-logit heuristic helpers |
| `use_cases/budget_frontier_planner.py` | Multi-budget SLA Pareto frontier planner and verbosity-trap baseline comparison |
| `use_cases/pricing_and_drift_recalibration.py` | Rate-card shock and confidence-drift recalibration audit |
| `use_cases/shadow_rollout_regret_audit.py` | Multi-domain shadow-rollout release gate and hindsight regret audit |
| `benchmarks/__init__.py` | Benchmark package entry |
| `benchmarks/bench_use_cases.py` | Offline wall-clock, memory, scaling, and baseline quality benchmark harness |
| `tests/test_calibrate.py` | Numerical stability, constant classes and serialization |
| `tests/test_policy.py` | Price ordering, boundary decisions, tie breaks and feasibility |
| `tests/test_evaluation.py` | Input rejection, held-out isolation, regret and baseline comparisons |
| `tests/test_use_cases.py` | End-to-end use-case invariants, validation, copy isolation, determinism, and benchmark CLI tests |

# Final matched native engineering pilot (Phase 11B)

Frozen design and outcome criteria: `validation/final_evaluation_protocol_20261221.md`. All rows retained; paired intervals are descriptive only. Four supported tasks, not full assembly.

## Nominal block

| Policy | Seed | Status | Completed scope | Simulated seconds | Failed attempts | Stops | Authority switches | Locks |
|---|---:|---|---|---:|---:|---:|---:|---:|
| adaptive_risk | 916703 | executed | True | 118.904 | 0 | 0 | 0 | 0 |
| fixed_mean | 916703 | executed | True | 118.904 | 0 | 0 | 1 | 0 |
| fixed_priority | 916703 | executed | True | 98.454 | 0 | 0 | 1 | 0 |
| fixed_risk | 916703 | executed | True | 118.904 | 0 | 0 | 1 | 0 |
| adaptive_risk | 916729 | executed | True | 118.904 | 0 | 0 | 0 | 0 |
| fixed_mean | 916729 | executed | True | 118.904 | 0 | 0 | 1 | 0 |
| fixed_priority | 916729 | executed | True | 98.454 | 0 | 0 | 1 | 0 |
| fixed_risk | 916729 | executed | True | 118.904 | 0 | 0 | 1 | 0 |

Paired comparisons (B − A, seconds):

| A | B | Paired completed | Mean time delta | Descriptive 95% bootstrap interval | Mean bounded loss delta | Standardized paired loss effect |
|---|---|---:|---:|---|---:|---:|
| adaptive_risk | fixed_mean | 2 | 0.000 | [0.000, 0.000] | 0.000 | — |
| adaptive_risk | fixed_priority | 2 | -20.450 | [-20.450, -20.450] | -20.450 | — |
| adaptive_risk | fixed_risk | 2 | 0.000 | [0.000, 0.000] | 0.000 | — |
| fixed_mean | fixed_priority | 2 | -20.450 | [-20.450, -20.450] | -20.450 | — |
| fixed_mean | fixed_risk | 2 | 0.000 | [0.000, 0.000] | 0.000 | — |
| fixed_priority | fixed_risk | 2 | 20.450 | [20.450, 20.450] | 20.450 | — |

All 8 envelopes checked against the frozen manifest; 238 recorded pose digests checked. Full analytical JSON includes empirical upper-tail CVaR, all pair records, missing/technical counts and independent safety indicators.

## Disturbed block

| Policy | Seed | Status | Completed scope | Simulated seconds | Failed attempts | Stops | Authority switches | Locks |
|---|---:|---|---|---:|---:|---:|---:|---:|
| adaptive_risk | 916703 | executed | True | 112.704 | 1 | 0 | 1 | 0 |
| fixed_mean | 916703 | executed | True | 112.704 | 1 | 0 | 1 | 0 |
| fixed_priority | 916703 | executed | True | 109.454 | 1 | 0 | 1 | 0 |
| fixed_risk | 916703 | executed | True | 112.704 | 1 | 0 | 1 | 0 |
| adaptive_risk | 916729 | executed | True | 147.154 | 1 | 0 | 1 | 0 |
| fixed_mean | 916729 | executed | True | 147.154 | 1 | 0 | 1 | 0 |
| fixed_priority | 916729 | executed | True | 109.454 | 1 | 0 | 1 | 0 |
| fixed_risk | 916729 | executed | True | 147.154 | 1 | 0 | 1 | 0 |

Paired comparisons (B − A, seconds):

| A | B | Paired completed | Mean time delta | Descriptive 95% bootstrap interval | Mean bounded loss delta | Standardized paired loss effect |
|---|---|---:|---:|---|---:|---:|
| adaptive_risk | fixed_mean | 2 | 0.000 | [0.000, 0.000] | 0.000 | — |
| adaptive_risk | fixed_priority | 2 | -20.475 | [-37.700, -3.250] | -20.475 | -0.841 |
| adaptive_risk | fixed_risk | 2 | 0.000 | [0.000, 0.000] | 0.000 | — |
| fixed_mean | fixed_priority | 2 | -20.475 | [-37.700, -3.250] | -20.475 | -0.841 |
| fixed_mean | fixed_risk | 2 | 0.000 | [0.000, 0.000] | 0.000 | — |
| fixed_priority | fixed_risk | 2 | 20.475 | [3.250, 37.700] | 20.475 | 0.841 |

All 8 envelopes checked against the frozen manifest; 262 recorded pose digests checked. Full analytical JSON includes empirical upper-tail CVaR, all pair records, missing/technical counts and independent safety indicators.

## Interpretation bounds

These are synthetic, seed-paired engineering experiments. Two seeds and a deterministic physical model cannot establish statistical significance, population effect size, robust tail risk, or worker-level inference. Authority switches need not imply improved allocation, and an initial assignment is recorded separately by policy traces rather than assumed human-to-robot transfer. Both blocks differ in worker and disturbances; no isolated cross-block causal model comparison. Inspect candidate and outcome traces before attributing performance differences.

## Realized executor trace explanation

Independent reading of each of the 16 verified outcome traces identifies the primary difference: the robot-priority policy assigns A3 to the robot, while each tested mean/risk/adaptive variant assigns A3 to the human. All eight nominal trials have identical A2 robot 18.956 s, A1 human 44.292 s, A4 robot 15.504 s; A3 is 15.050 s for robot versus 35.492 s for human. In all eight disturbed trials first A2 robot fails after 11.572 s, retry succeeds after 18.366 s, A1 human takes 44.292 s, and A4 robot takes 15.504 s. A3 robot remains 15.050 s; human has 18.272 s (916703) or 52.712 s (916729). Remaining tiny time differences reflect scheduling overhead/dwell. This is an observed allocation/outcome distinction within the matched profiles, not an empirical claim that human workers are inherently slower. It also does not establish why the policy must prefer one action across all future cases; inspect permitted predictions and candidate scores before changing cost models. Do not tune using this final holdout and later report it as independent evidence.

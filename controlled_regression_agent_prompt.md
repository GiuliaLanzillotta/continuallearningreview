# First message for the coding agent

Please implement **Checkpoint 1 only** of the controlled continual-regression experiment specified in:

`/Users/giulialanzillotta/work/cl_review/controlled_regression_experiment_spec.md`

Read the complete specification before writing code. Work only inside:

`/Users/giulialanzillotta/work/cl_review/experiments/controlled_regression/`

Do not edit the manuscript, bibliography, review notes, or specification.

For this checkpoint, implement:

1. the task-based stream generator with 64 examples per task, fixed ambient dimension 128, controlled active-rank schedules, and both stationary and abrupt coefficient regimes;
2. the prefix ridge evaluator and excess-historical-risk calculation;
3. explicit learner compute accounting, excluding generator, evaluator, comparator, and plotting work;
4. the exact adaptive RLS reference, which discovers active coordinates from the observed data and receives no `alpha`, future rank schedule, horizon, future observations, or generator seed;
5. deterministic tests for prefix identity, dynamic coordinate activation, compute counts on a tiny hand-checkable stream, and agreement between RLS and a direct batch ridge solve;
6. one tiny smoke run covering all three values of `alpha` and both coefficient regimes.

The experimental clock is fixed: one environment interaction is one task dataset, and every learner updates exactly once per task. Do not implement an update-frequency sweep. RLS is a known feasible reference, not a claimed optimum. Scientific performance is measured in risk; parameter equality is only a validation test for RLS.

Stop after Checkpoint 1. Report:

- files changed;
- exact commands run;
- complete test results;
- the smoke-run configuration and output location;
- any ambiguity or failed acceptance criterion.

Do not begin the comparison algorithms or the full 198-run sweep until I review this checkpoint.

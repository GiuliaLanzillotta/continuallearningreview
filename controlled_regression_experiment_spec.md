# Controlled-complexity continual regression: implementation specification

## Purpose and claim boundary

This experiment is a small, controlled test of the paper's compute--risk view of continual learning. It asks:

1. Can one fixed, schedule-agnostic reference learner solve streams with different feasible compute-scaling profiles?
2. How do representative continual-learning primitives move along a compute--excess-risk frontier when their own resource knob is varied?
3. Does the compute required to maintain a fixed tolerance change with the difficulty of the stream?

Recursive least squares (RLS) is a **known feasible reference**, not a claimed optimum. Its cost is an upper bound on the unknown environment complexity. The experiment must not be presented as a lower bound, an impossibility result, or evidence that RLS is the simplest possible algorithm.

## 1. Experimental unit and information model

Use a task-based, large-batch setting. Environment time $t=1,\ldots,T$ indexes tasks, and each task supplies a dataset

\[
D_t=\{(x_{t,n},y_{t,n})\}_{n=1}^{L},\qquad L=64.
\]

Every input has the same ambient shape, $x_{t,n}\in\mathbb R^{128}$. The learner receives the whole task dataset, updates exactly once, and is then evaluated. There is no update-frequency sweep: $\tau_t=t$ for every method. The task boundary is part of this experimental protocol, but the learner is not given the stream's difficulty parameter, future active ranks, future coefficients, horizon, or random seed.

One implementation of each learner must be used across all streams. Its output after task $t$ may depend only on $D_{1:t}$, its retained state, and internal randomness.

## 2. Historical-risk comparator

Use regularized cumulative squared loss

\[
F_t(\theta)=
\sum_{i=1}^{t}\sum_{n=1}^{L}
(y_{i,n}-x_{i,n}^{\top}\theta)^2
+\lambda\lVert\theta\rVert_2^2,
\qquad \lambda=10^{-2}.
\]

Let $\theta_t^\star$ be a minimizer of $F_t$. For learner $A$, report excess historical risk per observed sample,

\[
e_t(A)=\frac{F_t(\theta_t^A)-F_t(\theta_t^\star)}{tL}.
\]

The evaluator is not part of the learner and is excluded from training compute. It maintains

\[
G_t=\lambda I+\sum_{i\le t}\sum_{n\le L}x_{i,n}x_{i,n}^{\top},
\qquad
b_t=\sum_{i\le t}\sum_{n\le L}x_{i,n}y_{i,n},
\]

and computes

\[
e_t(A)=\frac{(\theta_t^A-\theta_t^\star)^\top G_t
(\theta_t^A-\theta_t^\star)}{tL}.
\]

Success concerns risk, not parameter equality. Parameter agreement with a batch ridge solve is used only to validate RLS.

## 3. Compute accounting

At each task, log total learner compute

\[
C_t=m_t c_t^{\mathrm{step}}+c_t^{\mathrm{cons}},
\]

including arithmetic used for optimization, projection, sufficient-statistic updates, and reads or updates of retained state. The primary proxy is scalar multiply-add operations. Also record wall-clock update time as an implementation diagnostic.

The main resource quantity is average compute per task through horizon $T$,

\[
\bar C_A(T)=\frac1T\sum_{t=1}^{T}C_t.
\]

Also save $C_t$ and cumulative compute so every summary can be reconstructed. Exclude data generation, evaluation, plotting, and the offline comparator.

Space is not a separate objective. Buffer capacity, basis rank, and state dimension must be logged because they determine computation. Unread stored state is not charged; accessing or updating it is.

## 4. Controlled environment family

### 4.1 Horizons, seeds, and summaries

Use $T_{\max}=64$ tasks of $L=64$ examples each and report literal prefixes

\[
T\in\{8,16,32,64\}.
\]

Use **three seeds for every reported condition**, including the stationary control and the abrupt continual regime. Report mean and standard deviation directly. Do not require individual-seed traces or ranges in the paper figures, although raw per-seed results must remain available.

### 4.2 Controlled active-rank growth

For $\alpha\in\{0,\tfrac12,1\}$, set the active input dimension in task $t$ to

\[
r_t(\alpha)=
\min\left\{128,
4+\left\lfloor16\bigl(t^{\alpha/2}-1\bigr)\right\rfloor
\right\}.
\]

All inputs remain 128-dimensional; coordinates above $r_t$ are exactly zero. A learner may discover that a coordinate has activated from the current data, but is never told $\alpha$, $r_t$, the next rank, or $T$. The same code must run for every $\alpha$.

Within the active coordinates, generate correlated Gaussian inputs:

\[
u_{t,n,1}=\xi_{t,n,1},\qquad
u_{t,n,d}=\rho_xu_{t,n,d-1}+\sqrt{1-\rho_x^2}\,\xi_{t,n,d},
\]

with $\rho_x=0.5$, $\xi_{t,n,d}\stackrel{\mathrm{iid}}\sim\mathcal N(0,1)$, and

\[
x_{t,n,d}=u_{t,n,d}/\sqrt{r_t}.
\]

The normalization keeps input norms comparable as rank grows. Correlation prevents the diagonal quadratic summary from becoming accidentally exact.

### 4.3 Two coefficient regimes

Run both regimes with three seeds.

1. **Stationary control.** Draw one $v\in\mathbb R^{128}$. Task $t$ uses the active prefix $w_t=v_{1:r_t}$. Previously active coefficients do not change.
2. **Abrupt continual regime.** Draw a fresh $v_t\in\mathbb R^{128}$ at each task. Task $t$ uses $w_t=v_{t,1:r_t}$. This creates the retention--plasticity problem.

In both cases,

\[
y_{t,n}=x_{t,n}^{\top}w_t+\eta_{t,n},
\qquad \eta_{t,n}\sim\mathcal N(0,0.1^2).
\]

The coefficient regime is generator metadata, not a label supplied to the learner.

## 5. Algorithms and native resource knobs

All methods implement:

```text
update(task_batch)
predict(x)
cost_state() -> task_compute, cumulative_compute
```

There is one update after each task. Do not vary update frequency. Do not create a Cartesian grid over generic gradient steps. Use one stable training recipe per gradient-based method and vary only the resource knob native to the primitive.

### 5.1 Exact adaptive RLS reference: one configuration

Maintain the inverse regularized Gram matrix $P=G^{-1}$ and $\theta$. The ambient parameter vector always has 128 coordinates, but computation may be restricted to coordinates observed to be nonzero. When a dormant coordinate first activates, initialize its coefficient to zero and expand $P$ with diagonal $1/\lambda$ and zero cross-terms.

Process the 64 examples in each task sequentially:

\[
u=Px,\qquad d=1+x^\top u,\qquad k=u/d,
\]

\[
\theta\leftarrow\theta+k(y-x^\top\theta),
\qquad P\leftarrow P-ku^\top.
\]

Symmetrize $P$ numerically when needed. This single procedure must match the direct prefix ridge solution at every tested task. Call it the **exact adaptive RLS reference**, never an oracle or optimal algorithm.

### 5.2 Current-task fine-tuning: one configuration

Optimize squared loss only on $D_t$. Use full-task or large-mini-batch gradient descent with one fixed, stable training recipe chosen during smoke testing. This method has no historical state beyond its parameters and optimizer state.

The number of gradient steps is **not** an experimental axis. Record the chosen value and keep it fixed across $\alpha$, horizons, regimes, and seeds.

### 5.3 Reservoir replay surrogate: four configurations

Use reservoir buffers with capacities

\[
B_{\max}\in\{32,128,512,2048\}.
\]

Buffer capacity is the replay primitive's resource knob. At task $t$, let $B_t$ be the actual number of stored examples before insertion of the new task. Fix one coverage fraction $\rho=1$ and process

\[
R_t=\lceil\rho B_t\rceil=B_t
\]

replay draws during the update. Thus every configuration processes one buffer-equivalent per task. Implement this as more optimization batches when the buffer is larger; the batch size itself can remain fixed. Insert the new task into the reservoir after the update.

Always distinguish:

- $B_{\max}$: storage capacity;
- $B_t$: actual buffer occupancy;
- $R_t$: replay examples processed at task $t$.

The fixed-coverage assumption is explicit. If $R_t$ were held fixed while $B_t$ grew, the sampled fraction $R_t/B_t$ would vanish. The experiment tests the consequence of maintaining coverage; it does not prove that every replay algorithm in every environment requires it.

### 5.4 Diagonal quadratic summary: one configuration

Maintain

\[
a_{t,d}=\lambda+\sum_{i\le t}\sum_{n\le L}x_{i,n,d}^2,
\qquad
b_{t,d}=\sum_{i\le t}\sum_{n\le L}x_{i,n,d}y_{i,n},
\]

and set $\theta_{t,d}=b_{t,d}/a_{t,d}$. Process only the current task. This is an EWC-like diagonal surrogate control. It costs $O(Lr_t)$ per task and is exact only when cross-coordinate terms are irrelevant.

### 5.5 Protected-subspace projection: four configurations

Maintain an orthonormal basis $Q\in\mathbb R^{r_t\times q_t}$ of protected past input directions using incremental modified Gram--Schmidt. Add residual directions above tolerance $10^{-8}$, capped at

\[
q_{\max}\in\{4,16,64,128\}.
\]

For each gradient step on the current task, project

\[
g_\perp=g-Q(Q^\top g),
\qquad
\theta\leftarrow\theta-\eta g_\perp.
\]

Update $Q$ from the new task only after updating $\theta$. Use one fixed, stable optimization recipe across all four $q_{\max}$ values. The protected-subspace cap is this primitive's resource knob.

For linear prediction, a complete retained span guarantees unchanged predictions on that span. A truncated basis guarantees this only on the retained directions. Neither guarantee implies low historical risk, because protection can prevent fitting new tasks.

### 5.6 Hybrid

Defer the hybrid until the required experiment is complete. Add it only if the first results leave a specific scientific question that composing replay and projection would answer.

## 6. Learning-rate development

Learning-rate choice is a development step, not a reported hyperparameter study. Try a small set such as

\[
\eta\in\{10^{-3},10^{-2},10^{-1}}
\]

on short smoke streams. For each gradient-based method, select a value that is numerically stable and learns the current task, record the choice, and freeze it for all reported runs. Do not run or report a formal 27-trajectory tuning protocol, and do not select a separate rate for each resource configuration.

## 7. Experimental size and expected compute

The required sweep has 11 configurations:

- 1 exact adaptive RLS reference;
- 1 current-task fine-tuning control;
- 4 replay capacities;
- 1 diagonal quadratic summary;
- 4 protected-subspace caps.

With 3 seeds, 3 values of $\alpha$, and 2 coefficient regimes, this gives

\[
3\times3\times2\times11=198
\]

maximum-horizon trajectories. Shorter horizons are prefixes and require no additional training runs. Each trajectory contains only 64 tasks and 4096 total examples in at most 128 dimensions. This should run comfortably on a laptop CPU. A server is unnecessary unless profiling reveals an implementation problem or the experiment is later expanded substantially. No GPU is required.

Before launching the sweep, benchmark one $T=64$ run of the largest replay buffer and the $q_{\max}=128$ projection method. Record wall time, peak memory, result size, and the forecast for all 198 runs.

## 8. Metrics, aggregation, and figures

Save one row per task with at least:

```text
seed, coefficient_regime, alpha, horizon, task,
algorithm, configuration_id, active_rank, excess_risk,
task_compute, cumulative_compute, average_compute,
buffer_capacity, actual_buffer_size, replay_examples_processed,
replay_coverage, protected_rank, gradient_steps,
wall_clock_update_seconds
```

At each horizon report:

- final-prefix excess risk $e_T$;
- mean-prefix excess risk $T^{-1}\sum_{t\le T}e_t$;
- worst-prefix excess risk $\max_{t\le T}e_t$;
- average compute $\bar C_A(T)$;
- first failure time for tolerances $\epsilon\in\{10^{-3},10^{-2},10^{-1}\}$.

Aggregate the three seeds with **mean and standard deviation**. Preserve raw seed-level rows, but paper figures need not show individual traces or ranges.

Required figures:

1. excess-risk trajectories for representative configurations;
2. average-compute versus mean-prefix excess-risk frontiers at $T=64$, one panel per $\alpha$, for stationary and abrupt regimes;
3. the corresponding worst-prefix-risk frontiers;
4. least measured average compute attaining each tolerance versus $T$ on log--log axes;
5. compute scaling for the main primitive configurations;
6. replay risk and compute across buffer capacities, reporting $B_t$, $R_t$, and coverage;
7. projection risk and compute across $q_{\max}$.

Pareto domination applies only to tested configurations. A feasible reference can demonstrate that a tested method is inefficient on this construction, but it does not identify the unknown optimum.

### Compute-scaling sanity checks

Fit late-horizon log--log slopes only as checks on the operation counter. They are not theoretical claims. With $r_t=\Theta(t^{\alpha/2})$, the leading per-task costs are:

| Method | Leading compute | Expected rank-induced exponent |
|---|---:|---:|
| adaptive RLS | $O(Lr_t^2)$ | $\alpha$ |
| diagonal summary | $O(Lr_t)$ | $\alpha/2$ |
| current-task gradient method, fixed recipe | $O(Lr_t)$ | $\alpha/2$ |
| projection | $O(Lr_tq_t)$ | between $\alpha/2$ and $\alpha$ |
| replay | $O((L+R_t)r_t)$ | depends on buffer growth until capacity |

A configuration has solved a stream at tolerance $\epsilon$ only if its excess risk remains within that tolerance. A low compute exponent alone is not success.

## 9. Validation criteria

1. Adaptive RLS matches a direct batch ridge solve at every tested task to relative parameter error below $10^{-8}$ and excess risk below $10^{-10}$, subject only to a documented conditioning adjustment.
2. New coordinates activate without any learner receiving $\alpha$, future ranks, or the horizon.
3. Shorter-horizon streams are literal prefixes of the $T=64$ stream for the same seed and condition.
4. Reservoir sampling has approximately uniform inclusion frequencies.
5. A projected linear update leaves predictions unchanged on the retained subspace to numerical precision.
6. Compute counters exclude evaluator and generator work and match hand calculations on a tiny deterministic stream.
7. Every plotted point can be regenerated from saved configurations and seed files.
8. Aggregation reports mean and standard deviation over exactly three seeds for both coefficient regimes.

## 10. Repository layout and staged execution

Work under:

```text
experiments/controlled_regression/
  README.md
  config.yaml
  environment.py
  evaluator.py
  costs.py
  algorithms/
    base.py
    rls.py
    finetune.py
    replay.py
    diagonal_summary.py
    projection.py
  run.py
  analyze.py
  tests/
  results/
  figures/
  report.md
```

Proceed in three checkpoints:

1. Implement the generator, evaluator, compute counter, adaptive RLS, and deterministic tests. Run a tiny smoke test.
2. Implement the four comparison mechanisms, select stable learning rates informally on short smoke streams, and benchmark the two most expensive configurations.
3. After the benchmark is approved, run the 198-trajectory sweep and generate the figures.

The final report must give exact commands, frozen configurations, tests, timing, failures, raw tidy results, and figure locations.

## 11. Permitted conclusions

The experiment may show that:

- one schedule-agnostic RLS implementation exactly tracks the prefix ridge solution across all tested streams;
- its measured cost changes with the active rank discovered from data;
- tested primitives trace different empirical compute--risk frontiers as their native resource knob changes;
- a tested configuration is Pareto-dominated by the feasible reference on a specified construction;
- replay storage and replay processing are distinct quantities linked here by an explicit fixed-coverage rule.

It may not establish that RLS is computationally optimal, that the rank schedule is a lower bound on environment complexity, that all instances of a primitive share the measured scaling, or that any method is universally suboptimal.

# Third Round — intervention utility and a learned binary selector

Frozen: 2026-11-30T17:49:16Z. **Bounded validation-only research diagnostic; no tuning on held-out outcomes.**

## What was implemented

An opt-in probe compares sampled Top-K and outside-pool one-peer merges from the **same immutable post-training snapshots**, using a scratch model and isolated randomness. It never changes the live learner or supplies feedback to a selector. Its target is immediate local validation utility, not harmful-collapse truth.

The optional `adaptive_bandit` policy learns two rank-local linear reward models (LinUCB). Features are bias, eligible-population fraction, K/eligible, prior entropy, clipped prior progress and maximum recent peer fraction. At a ready Normal round, it samples inside/outside with an epsilon mixture of UCB scores. The actual chosen merge's relative pre-to-post local validation gain is clipped to [-1,1] and updates only that arm. This reward is **not** the outside-versus-Top-K counterfactual advantage. Warmup, unavailable-pool and cooldown rounds make no learning update. One outside selection leads to the existing cooldown and fresh-window reset. V1/V2 remain selectable and the dashboard exposes the new experimental policy.

Settings were fixed before this matrix: alpha0.1, epsilon0.1, ridge1; ties prefer inside; defaults W10/L6/warmup10/cooldown5. Conditional branch probabilities are .05 or .95 when both actions are considered; forced rounds have inside probability1. Conditional peer sampling is uniform in the chosen pool. Action and peer probabilities, features, scores, observed rewards and update counts are logged for reproducibility. Every client starts a new local model/head per job; no cross-run fitted state or centralized selector exists.

## Frozen test round

All **72/72** jobs completed: three datasets × K1/K2 × four policies × seeds **[606, 707, 808]**, six MPI ranks each. All use label-skew/four labels per client, 60 rounds, two local steps, batch16, hidden32, train128/validation64 per client, one collaborator, uniform self-plus-peer averaging and summed tensor-L2 distance. Policy/K cases share initialization, data assignments and minibatch schedules within a seed/dataset. K2 adverse cases were retained. A timing pilot and three legacy-compatibility jobs are excluded from study totals.

Probes ran for every policy/client at rounds10/20/30/40/50: **2160** paired checks and **4320 extra validation passes**, with zero extra model messages because dense discovery already supplies snapshots. Probe initialization and evaluations preserve Python, NumPy, Torch and validation-loader RNG state. Probe computation, learned selection/updates and logging are included in observed runtime; probe evaluation time is separately recorded. Extra metadata/log bytes can differ by policy. Application payload is measured; wire overhead remains unmeasured.

Source fingerprint: `259ec4defaf642b28f624895081aa65f1999d3560c435c78a1c95e56b6961dab`. Driver/config/source hashes were checked throughout; raw dataset hashes were checked before and after. No profiles, features, rewards, thresholds or hyperparameters were chosen after observing evaluation outcomes.

## Learning comparison

The learned selector has lower mean final local-validation loss than Top-K on **all three K1 dataset cells**, with improvement in **6/9 dataset/seed pairs**. Its mean is higher on **all three K2 cells**, with improvement in **0/9 pairs**. MNIST/K1's mean difference is especially small relative to seed variation. Neither these means nor the probe sample counts establish reliable superiority.

On baseline checkpoints at K1, sampled outside merges helped immediately in **23/39 sustained-warning checks** versus **12/231 nonwarning checks**. At K2, only **1/12 warning checks** helped. The warning therefore supplies useful diagnostic separation in these K1 traces while still permitting harm, and does not justify assuming exploration will help at K2. These are small, correlated, sampled immediate-action observations, not collapse-detection precision estimates.

Keep V1 as the dashboard default and all variants selectable. No result here justifies promoting the learned method universally. Its chosen-merge reward differs from the probe's outside-versus-Top-K target; that objective mismatch, specialization and intervention dose remain plausible explanations requiring separate tests.

![Validation effects](third_round/validation_effects.png)

Differences are policy minus paired Top-K **final macro local validation loss**: negative is lower loss, positive higher. Values are mean ± sample SD across three seeds, followed by individual differences in seed order. The held-out test fields produced by the existing engine are not accessed or ranked by this analysis. These results do not establish global generalization or policy superiority.

| Dataset | K | Top-K mean loss | V1 − Top-K | V2 − Top-K | Learned − Top-K |
| --- | --- | --- | --- | --- | --- |
| mnist | 1 | 0.6216 | -0.1087 ± 0.2891 (+0.1692, -0.0874, -0.4079) | -0.0879 ± 0.3212 (+0.2498, -0.1238, -0.3896) | -0.0015 ± 0.2601 (+0.2875, -0.0750, -0.2169) |
| mnist | 2 | 0.5496 | +0.2284 ± 0.1828 (+0.4345, +0.1647, +0.0860) | +0.1613 ± 0.0575 (+0.1184, +0.1390, +0.2266) | +0.1595 ± 0.1261 (+0.3050, +0.0833, +0.0900) |
| fashion_mnist | 1 | 0.8380 | -0.0362 ± 0.2636 (+0.2038, +0.0060, -0.3184) | -0.0375 ± 0.4434 (+0.2584, +0.1762, -0.5473) | -0.1095 ± 0.3596 (+0.2759, -0.1681, -0.4361) |
| fashion_mnist | 2 | 0.6178 | +0.1406 ± 0.0626 (+0.0837, +0.2077, +0.1304) | +0.1583 ± 0.0414 (+0.1188, +0.2014, +0.1547) | +0.0923 ± 0.0940 (+0.0208, +0.0572, +0.1988) |
| kmnist | 1 | 1.0471 | -0.0406 ± 0.3552 (+0.3137, -0.0389, -0.3967) | +0.1655 ± 0.1577 (+0.2822, -0.0139, +0.2283) | -0.3343 ± 0.4141 (+0.1357, -0.6457, -0.4929) |
| kmnist | 2 | 0.7936 | +0.2027 ± 0.1172 (+0.1091, +0.3342, +0.1648) | +0.1311 ± 0.0304 (+0.0962, +0.1514, +0.1459) | +0.1155 ± 0.0911 (+0.2207, +0.0605, +0.0654) |

Across the equally weighted three datasets/seeds, descriptive learned-minus-Top-K mean differences are **-0.1484 for K1** and **+0.1224 for K2**. Cross-dataset pooling is descriptive only; per-dataset and individual-seed values above are the interpretable comparisons. More exploration or updates is not a success criterion.

| Policy | Jobs | Exploration starts | Actual outside choices | Learned updates |
| --- | --- | --- | --- | --- |
| top_k | 18 | 0 | 0 | 0 |
| adaptive | 18 | 148 | 212 | 0 |
| adaptive_v2 | 18 | 139 | 306 | 0 |
| adaptive_bandit | 18 | 327 | 327 | 2398 |

## Work and observed costs

Counts below sum over each policy's 18 jobs; times/logging bytes are per-job means. Runtime includes setup/evaluation/logging and the diagnostic overhead; probe seconds cover the measured paired merge/evaluation work, not scratch-model initialization. These single-host timings are descriptive and include startup/OS effects. Learned computation is included in runtime, without a separate model-fit timer. All policies pay the same number of extra probe evaluations; extra controller metadata is counted in logging bytes.

| Policy | Local steps | Model contributions | Discovery sends | Discovery payload bytes | Extra probe val passes | Mean probe seconds | Mean runtime seconds | Mean logging bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| top_k | 12960 | 6480 | 32400 | 3298320000 | 1080 | 0.1292 | 1.640 | 1095504 |
| adaptive | 12960 | 6480 | 32400 | 3298320000 | 1080 | 0.1308 | 1.664 | 1438914 |
| adaptive_v2 | 12960 | 6480 | 32400 | 3298320000 | 1080 | 0.1305 | 1.654 | 1485869 |
| adaptive_bandit | 12960 | 6480 | 32400 | 3298320000 | 1080 | 0.1270 | 1.636 | 1596405 |

## Warning interpretation versus immediate utility

The following uses only **Top-K baseline trajectories**, with continuous shadow histories and no controller resets. A sustained warning means at least three consecutive ready concentration/progress conjunctions at that scheduled checkpoint. Compare warning and nonwarning points without treating overlapping observations or clients as independent replications. Each utility is one sampled peer from each pool; positive means the outside merge has lower immediate receiver-local validation loss. Missing warning strata are unobserved, not zero utility.

| Dataset | K | Sustained warning | Checks | Outside helpful (>1e-8) | Outside harmful (<−1e-8) | Mean outside benefit |
| --- | --- | --- | --- | --- | --- | --- |
| mnist | 1 | False | 79 | 3 | 76 | -0.6457 |
| mnist | 1 | True | 11 | 6 | 5 | +0.1618 |
| mnist | 2 | False | 87 | 2 | 85 | -0.6228 |
| mnist | 2 | True | 3 | 0 | 3 | -0.3096 |
| fashion_mnist | 1 | False | 76 | 4 | 72 | -0.7140 |
| fashion_mnist | 1 | True | 14 | 8 | 6 | -0.0124 |
| fashion_mnist | 2 | False | 84 | 0 | 84 | -0.7880 |
| fashion_mnist | 2 | True | 6 | 0 | 6 | -1.0662 |
| kmnist | 1 | False | 76 | 5 | 71 | -0.6032 |
| kmnist | 1 | True | 14 | 9 | 5 | +0.3536 |
| kmnist | 2 | False | 87 | 3 | 84 | -0.5958 |
| kmnist | 2 | True | 3 | 1 | 2 | -0.0552 |

This supplies empirical warning/utility calibration data. It **does not silently recalibrate the frozen V1/V2 thresholds**, validate harmful-collapse precision/recall, or show that an immediate gain persists. Utility for every method's own trajectory is retained in the accompanying JSON/CSV. Candidate evaluations are diagnostic work and must not be advertised as free information for a future live controller.

## Verification and remaining limits

Three legacy jobs reran the frozen Second Round MNIST/N6/K1/seed101 Top-K, V1 and V2 profiles: selected peers, complete validation trajectories, controller records and all final model tensors match exactly. The archived earlier runs remain intact. Tests cover probe-on/off exact live models, optimizer, next batches, controller/choice logs and RNG; synthetic learned rewards and action/peer probabilities; forced rounds; test-data mutation; and real MPI/serial/repeat parity on IID and label-skew data. The final verification record is linked below and distinguishes executed checks from any unavailable independent handoff.

Independent software verification passed **305 standard backend tests**, **305 strict learning/MPI tests with no skips**, **14 frontend tests**, readiness/verdict checks, and fresh-CLI separate-process reproduction of 1,000 eligible selections with overwrite protection. Both documented small serial and MPI learned-controller examples also executed successfully.

The independent final numeric audit passed: 72 validation means, 24 grouped means/SDs, 54 paired differences, 2,160 paired utility checks, all 6,480 learned-controller reward/probability/update records, nine data/initialization pairings, 18 legacy rank checkpoint comparisons, 1,062 artifact hashes and the portable archive checksum. The saved verification JSON records exact commands and attribution.

Three seeds and short, small-subset runs are diagnostic evidence. Bandit changes timing/gating, dose and learning jointly; differences cannot be attributed to the learned component alone. Rewards and reported loss both concern the label-restricted local objective. **The same local validation set supplies feedback and reported loss, so this is not an independent out-of-sample evaluation of learned-policy quality; adaptation to validation noise remains possible.** A converged or specialized client is not necessarily suffering collapse. No multi-host or latency/bandwidth experiments were performed. Future work includes controlled fixed-dose/no-learning ablations, broader validation objectives, longer-horizon matched network forks, and the original network-condition experiments. Any learned-policy promotion needs fresh evaluation; the original project can be delivered with honest negative results.

## Saved artifacts and reproduction

[Protocol](third_round/protocol.json), [audit/checksums](third_round/audit.json), [verification](third_round/verification.json), [per-run results](third_round/per_run.csv), [means/SD](third_round/aggregate.csv), [paired differences](third_round/validation_deltas.csv), [warning/utility strata](third_round/utility_calibration.csv), [all paired probes](third_round/utility_probes.json).

Raw outputs are in `backend/runs/third-round-2026-11-30/` (ignored by Git); preserve them separately. It includes submitted configs, traces, checkpoint models, protocol, source snapshot, pilot, compatibility cases and process logs. The [design review](../research/2026-11-30-utility-bandit-protocol.md) records the safeguards. See [implementation instructions](../UTILITY_AND_LEARNED_SELECTION.md) and [independent results interpretation](../research/2026-11-30-third-round-results.md).

Portable raw archive: `third-round-2026-11-30.tar.gz` (54,108,837 bytes), SHA256 `422472271b7488921ce469bf130285da511e36f360381fa1ab0a19e6dd21fdd8`; adjacent `.sha256` file retained. Dataset caches are separate.


```sh
uv run --project backend --extra learning --extra mpi python scripts/third_round.py prepare --output backend/runs/third-round-reproduction
uv run --project backend --extra learning --extra mpi python scripts/third_round.py pilot --output backend/runs/third-round-reproduction
uv run --project backend --extra learning --extra mpi python scripts/third_round.py compatibility --output backend/runs/third-round-reproduction
uv run --project backend --extra learning --extra mpi python scripts/third_round.py run --output backend/runs/third-round-reproduction
uv run --project backend --extra learning --extra mpi --with matplotlib python scripts/analyze_third_round.py --input backend/runs/third-round-reproduction --output docs/reports/third_round_reproduction
```

Reproduction requires cached datasets and the retained Second Round protocol/raw compatibility cases. Use fresh roots; source/config changes stop the frozen study. Analysis outputs are regenerated from all completed jobs, without selecting favorable results.

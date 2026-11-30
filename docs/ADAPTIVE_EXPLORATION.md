# PeerShift adaptive exploration

`policy="adaptive"` runs a local rule-based controller around the existing PyTorch MNIST learner. Each client/rank observes its own completed collaboration choices and post-aggregation validation loss. Persistent concentration together with insufficient validation improvement temporarily raises exploration. This is a research heuristic, not a validated diagnosis of harmful collapse or a learned peer-selection model.

The existing Top-K, random, fixed-exploration and closest policies remain baselines. Adaptive selection uses exactly one collaborator and works with serial/MPI training and IID/label-skew data. It reuses the existing model, optimizer, validation evaluations, immutable post-training snapshots and receiver-side averaging.

## Run small examples

From the repository root, install the existing learning and MPI extras and use fresh output directories:

```sh
uv sync --project backend --extra learning --extra mpi --locked
adaptive_output=$(mktemp -d /tmp/peershift-adaptive.XXXXXX)
mpiexec -n 3 backend/.venv/bin/python -m peershift mpi-train \
  --config backend/configs/train_adaptive_label_skew.toml --output "$adaptive_output"
cat "$adaptive_output/summary.txt"
head -n 3 "$adaptive_output/controller.jsonl"
```

Use `train_adaptive_iid.toml` for IID data. Both example configs use three clients, one collaborator, K=1, 30 rounds, two local steps, batch size sixteen, hidden size sixteen, 64 training and sixteen validation examples per client and 64 held-out test examples. The label-skew example uses four labels per client, covering all ten digits globally. To run serial training, use `uv run --project backend --extra learning peershift train` with the same config and another empty output directory. MPI rank count must match client count. Add `--download` only when MNIST is not cached; MPI downloads remain rank-zero only.

Thirty rounds allow warmup and a full intervention cycle. Real-data examples do not guarantee a trigger: ongoing improvement or diverse collaboration should prevent it. Smoke completion is not evidence of a learning benefit. When comparing baselines, copy these settings and change policy only; the older three-round smoke configs have a different training budget. For fixed-exploration comparisons choose and document its separate `exploration_probability` rather than implicitly using the adaptive controller's probability.

## Signals and defaults

All fields are flat TOML keys, prefixed `adaptive_`:

| Key | Default | Meaning |
| --- | --- | --- |
| `adaptive_history_window` | 10 | Controller peer selections retained |
| `adaptive_loss_window` | 6 | Completed validation losses retained; even and at least four |
| `adaptive_warmup_rounds` | 10 | Minimum fresh observations since initialization/reset |
| `adaptive_patience` | 3 | Consecutive joint warnings before intervention |
| `adaptive_entropy_threshold` | 0.5 | Inclusive concentration threshold |
| `adaptive_min_relative_improvement` | 0.01 | Inclusive insufficient-improvement threshold |
| `adaptive_exploration_probability` | 0.5 | Outside-Top-K probability during Exploring; positive and at most one |
| `adaptive_exploration_rounds` | 3 | Exact Exploring selection count |
| `adaptive_cooldown_rounds` | 5 | Exact Cooldown selection count |

History must contain at least two selections; patience and durations are positive integers; warmup is nonnegative. Finite thresholds lie in 0..1. Settings are validated and saved in resolved config files; unused defaults also appear for baseline policies.

At selection round t, the controller uses only completed observations through t−1. Initial evaluation at round −1 is excluded. The current pre-aggregation loss, test loss/accuracy, labels, similarity values and immediate aggregation benefit do not enter the detector. Similarity is used by the underlying selector, as before.

Controller concentration is Shannon entropy of retained peer IDs divided by `log(min(eligible_peers, adaptive_history_window))`, clipped to 0..1 for numerical roundoff. This accounts for the largest diversity observable in that window. It is deliberately a separate `controller_entropy` field: existing eligible-peer-normalized telemetry entropy keeps its old definition. Small Top-K pools naturally concentrate selection; that alone is insufficient for intervention.

For a full loss window, split it into equal nonoverlapping old/recent halves and compare their mean losses:

`relative_improvement = (old_mean - recent_mean) / max(abs(old_mean), 1e-12)`

A value at or below the configured threshold means **no sufficient improvement**. This includes flat, worsening and converged zero-loss traces. It is not proof of a plateau, a recoverable problem or harmful concentration. Decisions require full peer/loss windows and enough fresh observations. Nonfinite losses are rejected rather than treated as warning evidence.

## State timing and randomness

- **Normal:** choose from the existing Top-K pool, with zero exploration. Reset warning patience when either signal fails, data is insufficient, or an outside-pool intervention is unavailable. On the required consecutive conjunction, enter Exploring before that selection.
- **Exploring:** use the existing fixed-exploration sampler for exactly the configured number of selections. The coin can choose Top-K even while the state is Exploring; state is not a guarantee of an outside-pool choice. Losses/rewards do not extend or shorten the period.
- **Cooldown:** use Top-K with zero exploration for exactly the configured number of selections, then return to Normal. No new trigger is permitted during cooldown.

At exploration completion, clear only controller history/loss windows, the fresh-observation count and warning patience. Preserve the client's public rolling history. Collect fresh observations during cooldown; Normal still requires full windows and warmup afterward. With persistent warnings and defaults: Normal selections 0–11, Exploring 12–14, Cooldown 15–19, then Normal. With continued concentration/stagnation, the next earliest exploration is round 27.

If K includes every eligible peer (including two-client networks), remain Normal and report `exploration_available=false` with an outside-pool-empty reason. No intervention is advertised when no different pool exists. Top-K and adaptive each select one actual peer; K remains a candidate-pool size. Closest alone retains multi-peer support.

The controller itself consumes no randomness. Normal/Cooldown use the existing Top-K path and preserve its peer RNG behavior without drawing an exploration coin. Exploring uses the existing independent per-client exploration-coin and peer-choice streams. All clients start from identical model weights and keep persistent batch iterators. One shared controller implementation serves serial and MPI; rank zero collects traces but never makes other clients' decisions.

## Records, budgets and limitations

Adaptive runs add `controller.jsonl`, one record per client-round, ordered by round/client. It records state before the decision, state used for selection, next state, effective probability, readiness/window counts, warning streak, entropy, old/recent loss means, relative improvement, signal flags, availability and reason. The observation field records the completed round's post-aggregation validation loss; detector signal fields describe prior observations. The transition list identifies `before_selection` versus `after_observation` and the round when a new state becomes effective.

Adaptive selection/aggregation/transport records additionally expose controller state and effective probability. Actual selection branches and fallback reasons remain visible. Baseline runs produce no controller file and preserve their previous selection/evaluation/diagnostic schemas and model/RNG behavior. Summaries add `controller_triggers`, `controller_rounds_by_state` and `outside_pool_selections`, distinguishing state occupancy from actual outside-pool choices.

There are no extra evaluations, candidate probes or model transfers. MPI keeps dense frozen-snapshot discovery: R×N(N−1) model transfers, R×N selected contributions and zero selected-payload retransmission. Controller JSON travels in the existing logging gather; encoded logging sizes and elapsed time include its additional overhead. Training remains R×N×local_steps optimizer steps. Compare policies with matched local work, partitions, initial weights, collaborator count, metric and averaging rule.

Tests cover exact synthetic state boundaries, isolated signals, noise/worsening/zero loss, finite observations, short histories, unavailable exploration and fresh windows. Controlled settings in training fixtures guarantee full cycles and retriggering for verification; they are not tuned research settings. Serial/MPI traces, choices, model tensors and budgets are compared on IID and label-skew fixtures, and altered held-out test data must not change decisions.

Current execution remains single-host CPU/MNIST, with existing deterministic-model assumptions and launcher timeouts. Resume/fault recovery, multi-peer adaptation, learned controllers and scientific superiority claims are outside this increment. Experimental tuning must use validation only with a declared budget; held-out tests remain reserved for reporting. Null or harmful exploration results are acceptable.

## Adaptive V2: variable episode sizing

The original `policy="adaptive"` remains **V1** with the same trigger, fixed probability/duration, state timing, seeded choices, and record schema. Select **Adaptive V1 · fixed episodes** or **Adaptive V2 · variable episodes** in the dashboard. The dashboard default remains V1. CLI/serial/MPI runs select V2 with `policy="adaptive_v2"`; shared example profiles are `train_adaptive_v2_iid.toml` and `train_adaptive_v2_label_skew.toml` under `backend/configs/`.

V2 is another deterministic rule-based policy, not a learned controller. It inherits V1's full/fresh windows, joint warning, patience, unavailable-pool suppression, cooldown, and controller-window reset. It changes only the size of an intervention once the existing joint trigger fires. Both versions exchange with one actual peer per client-round and use the same training/evaluation/model-discovery budgets. Episode lengths and outside-pool selection counts can differ.

At the trigger, calculate two **trigger margins**, each clipped to 0..1:

```text
entropy_margin  = clip((entropy_threshold - controller_entropy) / max(entropy_threshold, 0.01))
progress_margin = clip((min_relative_improvement - relative_improvement) / max(min_relative_improvement, 0.01))
score = (entropy_margin + progress_margin) / 2
probability = min_probability + (max_probability - min_probability) * score
rounds = min_rounds + floor((max_rounds - min_rounds) * score + 0.5)
```

These are untuned margins, not a probability of collapse or a calibrated severity estimate. Both signals exactly on their trigger thresholds give score zero and minimum intervention. Zero thresholds are safe because denominators have a 0.01 floor. With defaults, persistent single-peer choices and flat loss give score one. Flat and worsening losses can both saturate the progress margin, so the score does not finely grade every worsening trajectory.

The selected probability and duration stay frozen through that episode. Current-round observations, test outcomes, immediate aggregation benefit, and earlier episode outcomes never resize it. No early exit or extension is introduced. With a strong persistent warning, defaults explore rounds 12–16 and cool down 17–21; fresh-history requirements permit the next trigger no earlier than round 29. Exact timing otherwise depends on the chosen duration and signals.

Additional flat TOML settings (also saved as unused defaults for V1/baselines):

| Key | Default |
| --- | --- |
| `adaptive_v2_min_probability` | 0.25 |
| `adaptive_v2_max_probability` | 0.75 |
| `adaptive_v2_min_rounds` | 2 |
| `adaptive_v2_max_rounds` | 5 |

Probabilities must be finite in (0,1]; durations must be positive integers; each minimum must not exceed its maximum. V2 uses the common `adaptive_*` trigger/cooldown settings but ignores V1's fixed `adaptive_exploration_probability` and `adaptive_exploration_rounds` when sizing its episodes. The basic dashboard uses the displayed defaults; custom bounds can be set in CLI TOML configs.

V2 controller rows add `controller_version=2`, state-rounds remaining and an `episode` object containing its per-client ID, trigger round, signal margins, score, frozen probability/duration and pre-trigger recent validation mean. The final Exploring observation adds its endpoint loss/round; the final Cooldown observation adds its mean validation loss, sample count and endpoint round. These are descriptive observations across different horizons, not causal benefits, and never feed later sizing.

V2 summaries add `controller_episodes`, including actual outside-pool choices, observed exploration/cooldown counts, and completion flags/status. An episode cut off by the end of a run is marked truncated; missing endpoints are not fabricated. V1 keeps its old summary/record fields. Existing configurations remain valid; resolved configs gain the four V2 defaults.

The dashboard's expanded plot-data section includes controller probability, trigger margin, duration and reason. To compare versions, run V1, select its completed saved experiment, and click **Pin current run**. Run V2 with the same seed, rounds, clients, partition and other shared settings, then open it. The comparison uses all clients regardless of the plot filter and shows accuracy, validation loss, triggers, Exploring occupancy, outside choices, work, discovery counts and runtime. It checks shared settings, initial-model fingerprint, dataset class, code-source fingerprint, saved partitions and measured work budgets. Mismatched or missing evidence is explicitly flagged; imported older/serial runs can remain descriptive without verified matching.

Only version-specific V2 sizing parameters, policy name and cache path are excluded from the shared-config comparison. Do not change a version's bounds based on held-out test results. One matched seed does not establish superiority; paired multi-seed experiments and validation-only tuning remain future evaluation work. Negative or adverse V2 results are acceptable. See the [methodological review](research/2026-11-30-adaptive-v2-controller-review.md) for limitations.

## Optional learned binary policy

V1 and V2 retain the contracts above. The separately named `adaptive_bandit` method learns an inside/outside pool choice from actual local validation rewards, with a different decision gate and one-round outside actions. Optional offline utility probes never feed either method. See [utility and learned-selection instructions](UTILITY_AND_LEARNED_SELECTION.md).

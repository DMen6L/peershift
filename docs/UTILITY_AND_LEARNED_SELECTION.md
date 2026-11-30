# Intervention utility and experimental learned selection

The optional `adaptive_bandit` policy learns whether to sample within Top-K or outside it. V1 (`adaptive`) and V2 (`adaptive_v2`) retain their behavior. All three work in serial/MPI IID/label-skew learning and the dashboard. The learned policy is experimental; it is not a validated collapse detector or a promised improvement.

## Run a small example

Install the existing learning/MPI extras as described in the backend guide. With cached datasets, from the repository root:

```sh
bandit_output=$(mktemp -d /tmp/peershift-bandit.XXXXXX)
uv run --project backend --extra learning peershift train --config backend/configs/train_adaptive_bandit_label_skew.toml --output "$bandit_output"
```

For actual three-rank MPI, use a different fresh directory:

```sh
bandit_mpi_output=$(mktemp -d /tmp/peershift-bandit-mpi.XXXXXX)
mpiexec -n 3 backend/.venv/bin/python -m peershift mpi-train --config backend/configs/train_adaptive_bandit_label_skew.toml --output "$bandit_mpi_output"
```

The dashboard offers **Experimental learned · binary bandit**, with the usual 2–6-client limit. Its basic form uses defaults and leaves optional utility probes disabled. Custom bandit/probe settings use TOML configs and the training CLI.

## Learned decision contract

Each rank owns two six-feature ridge models. Features, available before selection, are bias, `(N−1)/(N+9)`, `K/(N−1)`, prior controller entropy, prior relative validation progress clipped to [-1,1], and largest peer frequency in recent history. Identical initial heads do not imply pooled training; each client updates from its own observations.

The LinUCB score is `x·solve(A,b) + alpha*sqrt(x·solve(A,x))`. Ties choose inside. With both actions available, outside probability is `epsilon/2 + (1−epsilon)*outside_wins`. A dedicated seeded controller RNG samples the action. Inside/outside peers are then sampled uniformly by the existing selector. There is exactly one actual collaborator, local receiver aggregation and the same dense post-training snapshot discovery as other policies.

Default `bandit_alpha=0.1`, `bandit_epsilon=0.1`, `bandit_ridge=1.0`. Alpha must be nonnegative, epsilon in (0,1], ridge positive, all finite. Each job resets its heads. The branch probability and selected-peer probability are distinct: peer propensity is branch propensity divided by its pool size.

The learned method acts at every ready Normal round; it does not require V1's joint warning or patience. An outside choice lasts one round, followed by the existing cooldown and cleared controller windows/fresh warmup. No fit occurs during forced warmup/cooldown or when the outside pool is empty. Public histories remain intact.

Reward is `clip((pre_merge_local_validation_loss − actual_post_merge_local_validation_loss) / max(abs(pre_merge_loss),1e-12), -1,1)`. Only the chosen arm updates `A += outer(x,x); b += reward*x`. This observed reward is not a counterfactual advantage over staying with Top-K. Test metrics and diagnostic alternatives never enter rewards. Controller records save features, scores, branch/peer probabilities, reward and update counts; ordered records, config and seed reconstruct both heads.

## Optional paired utility probes

Set `utility_probe_interval=10` (zero/default disables). At scheduled zero-based rounds after configured warmup, every client uses a scratch model to compare one independently sampled Top-K merge with one outside-pool merge from the same immutable post-training snapshots. Positive `outside_benefit = inside_loss − outside_loss` means the sampled outside action has lower immediate local-validation loss.

`utility.jsonl` records readiness, continuous-shadow warning evidence, candidate IDs/probabilities, both losses, benefit, time, and extra validation counts. The shadow uses completed observations only and no controller resets. It is separate from each live controller's reset history. Empty outside pools record an unavailable result with no evaluations.

Scratch construction and evaluation preserve Python/NumPy/Torch and validation-loader RNG; diagnostic peer sampling has a separate stream. Probes never update models, optimizers, live histories, bandit heads or live RNG. Their outcomes are offline action-utility observations, not harmful-collapse labels or long-horizon recovery evidence. Two extra validation passes per available checkpoint are explicitly charged. Dense discovery supplies both peer snapshots; no additional model messages are needed, while extra logging and computation remain costs.

## Evaluation and limits

[Third Round](reports/THIRD_ROUND.md) compares Top-K, V1, V2 and learned selection on fresh seeds with matched data/work/messages, both K1 and adverse K2 cases, frozen settings and validation-only analysis. It retains all outcomes. Three short seeds do not establish superiority. The bandit changes gating, timing and dose together; a future no-learning/fixed-dose ablation is needed to isolate learning. Local label-restricted validation rewards may conflict with broader generalization.

The [protocol review](research/2026-11-30-utility-bandit-protocol.md) and [methodological review](research/2026-11-30-adaptive-selector-next-step.md) explain why standard bandit guarantees do not automatically apply to an evolving network of learning clients. Future threshold calibration or learned-policy promotion requires separate development data and fresh evaluation. Held-out tests stay outside tuning.

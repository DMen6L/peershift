# MPI model transport prototype

This feature exchanges actual MLP parameter buffers between independent MPI ranks and averages only at each receiver. The original `mpi-demo` does not train models, load MNIST, or discover similar peers. The `mpi-collaborate` increment below adds dense discovery and core selection/merging without training. These fixtures isolate transport behavior; the separate `mpi-train` runner described below now integrates IID closest-peer learning.

## Install and run

A compatible MPI runtime and `mpiexec` must already be installed. Initial verification uses Open MPI 5.0.11, Python 3.12 and mpi4py 4.1.2 on one host. Multi-host deployment is not yet validated.

From the repository root, install extras once before launching ranks:

```sh
uv sync --project backend --extra learning --extra mpi --locked
mpi_output=$(mktemp -d /tmp/peershift-mpi.XXXXXX)
mpiexec -n 3 backend/.venv/bin/python -m peershift mpi-demo \
  --config backend/configs/mpi_demo.toml --output "$mpi_output"
cat "$mpi_output/summary.txt"
head -n 3 "$mpi_output/exchanges.jsonl"
```

The launcher rank count must equal `num_clients`; the output directory must be empty. Run the installed Python executable under MPI, rather than launching several concurrent `uv sync` operations.

Configuration defaults are three clients, three rounds, hidden size eight, and own-model weight 0.5. All parameters of client r's initial model are filled with r+1 for this fixture; actual training continues to use identical initial weights. Change `pattern` in a copied TOML file to:

- `ring`: rank r requests rank (r+1) modulo the client count.
- `many_to_one`: rank zero requests rank one, and all other ranks request rank zero. This includes mutual selections, multiple requesters and ranks with no incoming requests.
- `rotating`: rotate the non-self peer offset each round.

Each rank owns one model. Every round freezes current parameters, exchanges snapshots, and averages the receiver's own and selected peer's snapshots. The averaged model becomes the next round's source. The root collects only control/log data, not models for centralized averaging.

## Transport contract

`MPITransport.exchange(state, selected_peer, round_index)` is collective over a private communicator. Every rank must participate in the same sequential rounds beginning at zero. The result is an independent received state dictionary plus rank-local metrics. Call `close()` collectively after the final exchange.

Only nonempty dense CPU float32 tensors are supported. Scalar and noncontiguous tensors can be packed; unsupported dtypes, empty tensors and nonfinite values fail validation instead of being silently converted. Parameter names are sorted; a layout hash covers both names and shapes. All ranks must share a layout, which remains fixed across rounds.

All ranks first share small validation records containing the round, requested peer and layout identity. Any announced input error rejects the round on all ranks before payload operations begin. Each receiver posts an explicit-source receive, each sender posts nonblocking sends to every requester, and all requests complete before the round-end barrier. Owned send buffers remain immutable throughout. Runtime MPI errors abort the job; this version does not recover failed ranks. Callers must abort if they fail outside collective validation, since a missing rank cannot be rescued by a barrier.

The demo exits nonzero for setup errors (including mismatched process counts and nonempty output directories). A launcher timeout is required for automated tests; arbitrary process crashes or omitted collective calls are not internally recoverable.

## Outputs and accounting

- `config.toml`: resolved demo settings.
- `manifest.json`: dependency/runtime versions and explicit fixture limitations.
- `exchanges.jsonl`: peer IDs, send/receive counts, model bytes, source/received/averaged hashes, first parameter value, snapshot-preservation check and timings.
- `summary.json` and `summary.txt`: aggregate application payload counts and human-readable status.

A receiver gets one model per round; a sender may serve zero or multiple receivers. Sent and received totals describe the same transfers and must not be added as though they were separate exchanges. Model bytes are exact application-buffer sizes. Metadata/log byte fields measure logical encoded JSON records, excluding Python pickling and MPI framing; collective algorithms may transmit them more than once. Timing-dependent log record sizes and timing fields are excluded from deterministic log comparisons. Setup broadcasts, final synchronization and MPI internal overhead are not included in these byte totals. Wire bytes are unmeasured.

The fixed-peer demo performs no similarity discovery: its peer choices are fixture inputs. The `mpi-train` runner below implements and separately accounts for dense frozen-snapshot discovery. Copying all models to all ranks is not a free sparse exchange.

## Verification

```sh
uv run --project backend --extra learning --extra mpi pytest backend/tests \
  --require-learning --require-mpi
```

The explicit flags fail if required dependencies/launcher are missing; MPI tests are optional in lightweight environments. A sandbox may need permission for MPI to open local sockets. Tests use real `mpiexec` processes with timeouts, known-model averaging references, multiple topologies, repeated rounds, large payloads and invalid input cases.

Protocol references: [mpi4py tutorial](https://mpi4py.readthedocs.io/en/stable/tutorial.html), [request completion API](https://mpi4py.readthedocs.io/en/stable/reference/mpi4py.MPI.Request.html), and [MPI buffer-completion rules](https://www.mpi-forum.org/docs/mpi-5.0/mpi50-report/node76.htm).

## Multi-peer core collaboration

`mpi-collaborate` connects real MPI transfers to the existing SONAR-style closest-peer selector, similarity metrics and receiver-local aggregation. It runs distinct seeded MLP fixtures without training or a dataset. The single-peer `mpi-demo` command and `MPITransport.exchange` remain supported.

After installing the extras above, run from the repository root:

```sh
collaboration_output=$(mktemp -d /tmp/peershift-collaboration.XXXXXX)
mpiexec -n 4 backend/.venv/bin/python -m peershift mpi-collaborate \
  --config backend/configs/mpi_collaboration.toml --output "$collaboration_output"
cat "$collaboration_output/summary.txt"
head -n 4 "$collaboration_output/collaborations.jsonl"
```

Defaults are four ranks/clients, three rounds, two collaborators, hidden size eight, seed 42 and a twenty-round history. Each fixture MLP is initialized with seed `(seed + rank) % 2**63`; this intentionally differs from identical initial weights for real learning. Supported settings are `policy="closest"`, `similarity_metric="sum_tensor_l2"` or `"flat_l2"`, and `aggregation_rule="uniform_self_and_peers"` or `"fixed_self"`. Uniform averaging gives self and each of m peers weight 1/(m+1). Fixed-self averaging uses `own_weight` for self and divides the remainder among peers. Rank count must equal `num_clients`, with 1 ≤ `num_collaborators` < `num_clients`.

Each round freezes the rank's current model, acquires all other ranks' frozen snapshots, scores them locally and selects the m nearest peers (ties by rank). Each receiver merges only its selected snapshots; it reuses exactly the snapshots acquired for discovery. The merged local model becomes the next round's source. No rank centrally selects peers or aggregates models. Tensor names are sorted for discovery scoring so ranks use the same distance summation order. Selected peers retain distance/rank order for aggregation; history stores canonical peer sets by round.

### Generalized transport interface

`MPITransport.exchange_many(state, peers, round_index)` returns `(received_states, metrics)`. `received_states` is a tuple aligned with the supplied nonempty list/tuple of distinct non-self rank IDs. Peers may differ in number and order across ranks. Duplicate, self, out-of-range or noninteger IDs are rejected collectively. Existing layout, dtype, immutable-buffer, sequential-round and abort guarantees also apply. One call advances the transport round once, regardless of peer count. `exchange` wraps a one-peer call and retains its scalar return and metric fields.

For discovery the runner requests every other rank through `exchange_many`. All nonblocking receives and sends finish before selection or aggregation. There is no second exchange, extra round advancement, or selected-payload retransmission.

### Discovery cost and artifacts

Dense exact discovery is a correctness reference, not sparse or communication-efficient gossip. Per round, N clients transfer N(N−1) snapshots. The Nm selected model contributions are uses of those received snapshots, not extra messages. The default run therefore has **36 discovery transfers, 24 selected contributions and 12 aggregation events**. Self weights are 1/3 and each selected peer has weight 1/3.

`collaborations.jsonl` contains one record per client-round, ordered by round then rank: discovery peers and hashes, selected peers and aligned distances/hashes, actual aggregation weights, source/merged hashes, rolling group metrics, and timings. `history_rounds`, `peer_selection_entropy`, `adjacent_peer_set_repetition_rate` and `unique_collaborators` have the same meanings as the serial closest-policy logs; preceding history uses `_before_selection` fields. Repeated m-peer groups can have nonzero entropy without exploration.

`discovery_sent_model_bytes`/`discovery_received_model_bytes` and corresponding message counters measure actual application-buffer transfers. Sent and received totals balance and describe the same traffic; do not add them together. `selected_model_contributions` counts model uses, while `selected_payload_retransmission_messages` and `selected_payload_retransmission_bytes` are zero. Control metadata, logging record sizes and collective-call counts remain separate. As in the original demo, encoded JSON sizes exclude pickle/MPI framing, setup broadcasts, final synchronization and physical collective overhead. Wire bytes are unmeasured.

Outputs also include resolved `config.toml`, `manifest.json`, human/machine summaries and each rank's `rank-<id>/final_model.pt` checkpoint. Models are written by their owning ranks, not gathered by rank zero. The manifest records the Git revision when available, dependencies, fixture initialization and discovery mode. `runtime_seconds` is rank zero's elapsed time through result collection/checkpoint writing, before final synchronization. Checkpoints can be loaded with `torch.load(path, weights_only=True)` for small serial-reference comparisons. This runner assumes a shared output path on one host; multi-host deployment remains unvalidated.

Separate-process reproducibility compares model tensors and deterministic record values, excluding timing fields and timing-dependent logging sizes. Verification uses the strict learning/MPI suite above, real launchers with process-group timeouts, full-tensor serial references, malformed inputs and large multi-request payloads. IID and controlled label-skew MPI training are available below; adaptive exploration is implemented, while network experiments remain future work.

## IID training across MPI ranks

`mpi-train` connects local MNIST learning to the same real model transport. Each rank owns one MLP, SGD optimizer, IID training/validation indices, persistent minibatch iterator and collaboration history. Initial weights are identical across clients. Training supports `policy="closest"`, `"top_k"`, `"random"` and `"fixed_exploration"`, with both existing distance metrics and both aggregation rules. Each rank uses the existing selection functions with the same persistent per-client selection and exploration random streams as serial training.

From the repository root, after installing the learning and MPI extras:

```sh
training_output=$(mktemp -d /tmp/peershift-mpi-training.XXXXXX)
mpiexec -n 3 backend/.venv/bin/python -m peershift mpi-train \
  --config backend/configs/train_mpi_closest.toml --output "$training_output" --download
cat "$training_output/summary.txt"
head -n 3 "$training_output/evaluations.jsonl"
```

Only rank zero downloads missing MNIST files. Other ranks wait for its setup result, then open the shared cache with downloads disabled. Omit `--download` once cached. Missing data or root setup errors terminate the job; inconsistent dataset sizes are rejected collectively. Unexpected rank-local training, evaluation or output failures abort the MPI job. Automated launchers must still enforce process-group timeouts; this is not rank-failure recovery.

The small profile uses three clients, three rounds, two local steps per round, batch size sixteen, 64 training and sixteen validation examples per client, 64 held-out test examples, and hidden size sixteen. The default seed is 42. Each receiver selects one closest peer and averages at weights 1/2 self, 1/2 peer. Change `num_collaborators` to use multiple peers (strictly less than client count); `own_weight` controls only `fixed_self` averaging. Configuration is the same `TrainingConfig` used by serial training, so the profile can also be passed to `peershift train` for a reference run. Rank count must match `num_clients`, and output directories must be empty.

### Training rounds and reference parity

Each rank trains for exactly `local_steps` using only its assigned training subset. Iterators retain their position and shuffle-generator state across rounds and epoch boundaries. All ranks finish training and freeze snapshots before discovery payloads are posted. Each receives all other clients' snapshots, selects collaborators locally, and aggregates only at the receiver. No centralized model aggregator exists. Discovery snapshots selected for averaging are reused without retransmission.

Partition generation and client initialization are shared with the serial runner. Minibatch shuffles use an independent generator seeded with `seed + client_id + 1`. Received tensors are restored to the serial model's state-dictionary order before scoring, avoiding distance-rounding differences from alphabetical packing. The parity contract is same configurations, corpus, partitions, initial weights, batches, peer choices and complete updated tensors, with float32 `rtol=1e-6`, `atol=1e-6`. Current verification is single-host CPU with the deterministic MLP and `ToTensor`; it does not extend to random transforms, dropout, arbitrary architectures or cross-platform bitwise equivalence.

Local validation is evaluated immediately before and after merging. Held-out test results are observational and never enter selection or aggregation. Initial evaluation uses round -1. Positive aggregation benefit is the validation-loss reduction from the entire merge; it does not attribute benefit to an individual peer or establish long-term improvement. Controlled label-skew learning is now available; adaptive exploration is implemented in both training runners.

### Training outputs and costs

- `config.toml`, `partitions.json` and `manifest.json`: resolved settings, exact disjoint train/validation indices, held-out test indices, initial-model fingerprint, code/runtime versions and discovery semantics.
- `selections.jsonl`, `evaluations.jsonl` and `aggregation.jsonl`: serial-compatible policy records, ordered by round then client. Root gathers diagnostics only; all scoring, evaluation and aggregation happen at the owning rank.
- `exchanges.jsonl`: real discovery message/byte counts, selected snapshot hashes, pre-/post-training and merged hashes, timings and source-preservation checks. `snapshot_sha256` is the frozen post-training source. `pre_training_sha256` is the model immediately before local steps.
- `rank-<id>/final_model.pt`: each rank writes its own final model, loadable with `torch.load(path, weights_only=True)`.
- `summary.json` and `summary.txt`: learning diagnostics, local-step/event counts, actual discovery payload totals, selected contributions, and zero selected-payload retransmissions.

The default profile has **nine aggregation events, eighteen total local steps, eighteen discovery transfers and nine selected contributions**. Discovery counts follow R×N×(N−1), while selected contributions follow R×N×m. Contributions are not extra transfers; sent and received totals describe the same traffic. Metadata and logging counters measure logical JSON records/collective participation, excluding setup broadcasts, initial-evaluation gathering, final checkpoint synchronization and MPI framing. Wire bytes remain unmeasured. Full model discovery is dense, not sparse communication.

`runtime_seconds` covers MPI setup (including loading/downloading), training, communication, evaluations and checkpoint completion before root writes the summary. Per-rank phase and complete algorithm-round durations are recorded separately, as defined below. Summary `additional_validation_seconds` sums rank times; it is not parallel wall time. The serial runner's existing runtime boundary differs, so do not interpret their raw runtime fields as a controlled performance comparison.

The strict suite includes real MPI training with offline deterministic datasets, serial-reference comparison of choices/diagnostics/final tensors, epoch-boundary continuation, separate-launch reproducibility, root-only download calls and bounded setup/local-training failure cases. Small cached-MNIST runs are execution checks, not evidence of policy superiority. Multi-host runs and controlled network experiments remain pending; rule-based adaptive control is implemented. Controlled label-skew partitions are available in both training runners.


### Timing boundaries and code provenance

MPI training records elapsed phases using each rank's local clock; no timestamps from different ranks are subtracted. `training_seconds`, `additional_validation_seconds`, `selection_aggregation_seconds` and `post_aggregation_evaluation_seconds` describe local work. `training_alignment_seconds` measures an explicit barrier after local training, snapshot creation and pre-aggregation validation. Discovery starts only after every rank reaches that point.

Transport adds `metadata_collective_seconds` and `model_payload_seconds`, alongside `synchronization_seconds`; these phases are contained within `exchange_seconds`, so do not add them to it. MPI phase durations include communication/progress waiting and are not isolated wire latency measurements. These transport timing fields are also available in the earlier fixture commands.

`logging_gather_seconds` measures collection of each rank's round records. Root's `logging_write_seconds` includes writing and flushing selections, evaluations and aggregation diagnostics to their streams (no fsync); other ranks report zero for this field. `round_completion_wait_seconds` measures the subsequent completion barrier. `round_seconds` spans the whole algorithm round through that barrier, including those log operations. Its own timing gather and final exchange-telemetry writes necessarily happen afterward and are excluded. They remain inside total `runtime_seconds`.

Every exchange record has `max_round_seconds`, the maximum rank-local elapsed duration for that round. Summary `round_timings` contains these maxima and `total_max_round_seconds` sums them. This is a sum of slowest-rank algorithm durations, not summed CPU time or a replacement for whole-job runtime. The extra `training_alignment_calls`, `round_completion_calls` and `round_timing_collective_calls` counters count rank participations in the two new barriers and timing gather. Timing-gather object serialization bytes are unmeasured; existing logging byte fields still describe only the main encoded round records. Payload transfer counts and selected-model contributions are unchanged. Timing and timing-dependent record sizes are excluded from reproducibility comparisons.

The MPI training manifest captures provenance before writing result artifacts: `code_revision` identifies the source repository's HEAD, `code_worktree_dirty` is true for tracked/staged changes or nonignored untracked files anywhere in that repository, and `code_source_sha256` fingerprints relative paths and bytes of all Python files under the executing package. Git queries are anchored to that package, independent of launch directory. If Git is unavailable, the revision is `"unavailable"` and dirty status is null, never falsely clean. Source hash is independently available when the files can be read (otherwise null). Dirty state may reflect documentation/test changes as well as source changes. The hash identifies package Python sources, not dependencies, datasets or a recoverable copy of uncommitted edits; retain/commit the actual code when saving research results.


### Baseline selection policies in MPI training

The three additional small profiles are `backend/configs/train_mpi_top_k.toml`, `backend/configs/train_mpi_random.toml` and `backend/configs/train_mpi_fixed_exploration.toml`. They match the existing MPI closest profile's seed, three clients, local work, model, IID partitions, one collaborator, summed tensor-L2 metric and uniform self/peer weights. Only the policy and its applicable settings differ. For example, using the same installation as above:

```sh
policy_output=$(mktemp -d /tmp/peershift-mpi-top-k.XXXXXX)
mpiexec -n 3 backend/.venv/bin/python -m peershift mpi-train \
  --config backend/configs/train_mpi_top_k.toml --output "$policy_output"
cat "$policy_output/summary.txt"
```

Use a fresh output directory for each run; add `--download` only if MNIST is not cached. Each profile also works with serial `train`. These are execution examples, not a completed multi-seed policy evaluation.

- `top_k` chooses one peer uniformly from its K most similar eligible peers. K is a candidate-pool size; it never increases the collaborator count. The example K=1 matches closest-one selection, while larger K permits sampling among several candidates.
- `random` chooses any eligible peer uniformly. K remains subject to the shared configuration validation but does not determine its choice.
- `fixed_exploration` chooses outside the Top-K pool with `exploration_probability`, otherwise from inside it. If K contains every eligible peer, exploration falls back to Top-K with `fallback_reason="no_outside_candidates"`. The example has K=1 and probability 0.1, so an outside candidate exists.
- `closest` retains deterministic nearest-m selection and remains the only policy supporting `num_collaborators > 1`. Configurations requesting multiple collaborators for the scalar-peer policies fail before training.

Selection randomness is rank-local: `Random(f'{seed}:client:{rank}')` selects peers and `Random(f'{seed}:exploration:{rank}')` makes exploration decisions. Both streams persist across rounds and are independent of minibatch shuffles. Histories, branch labels and fallback reasons match the serial runner. No test loss or validation loss enters these policy choices.

For Top-K/random/fixed exploration, `selections.jsonl` retains scalar `selected_peer`, `entropy`, `repetition_rate` and `unique_peers`; diagnostics retain scalar distance and preceding-history fields. Closest records retain their existing peer-list schema. The uniform transport record in `exchanges.jsonl` always uses `selected_peers` as a list and now identifies policy, selection branch, fallback and actual aggregation coefficients. Scalar policies have one entry in this transport list, not multiple collaborations.

All four policies acquire every other rank's frozen snapshot each round, including random selection, to keep information availability and discovery budgets consistent in this reference implementation. Random selection does not inherently require this discovery; selected-only random transport is a future optimization with different traffic semantics. Count N(N−1) actual discovery transfers per round and Nm selected contributions, with zero retransmission. Match collaborator count, metric, weights, partitions, initial models and training budgets when comparing policies; do not infer learning superiority from greater diversity or small smoke runs. The historical history-exclusion helper is still a separate primitive, not an adaptive training policy.

Verification compares complete serial/MPI tensors, selections, evaluations, aggregation diagnostics, and final peer-selection/exploration RNG states. It covers both metrics/rules, probabilities 0/0.5/1, pool-exhaustion fallback, bounded histories and shuffled epoch continuation. Separate-launch CLI checks include every policy.

## Controlled non-IID partitions

The same `mpi-train` command accepts `backend/configs/train_label_skew.toml`. Its three clients each receive four classes with fixed train/validation counts, covering all ten MNIST digits across the network. Rank zero allocates once and broadcasts exact indices and label-assignment digests; workers validate local label metadata before training. Existing peer policies, full-snapshot discovery accounting and averaging remain unchanged. See [non-IID data instructions](NON_IID_DATA.md) for the complete contract and paired serial/MPI commands.

## Adaptive peer selection

`mpi-train` also supports `policy="adaptive"` for single-peer IID and label-skew training. Each rank owns its controller; decisions use only prior local peer choices and completed validation losses. Existing discovery, model averaging, initialization and training budgets are preserved. Controller traces join the existing logging gather. See [adaptive instructions](ADAPTIVE_EXPLORATION.md) for 30-round examples, explicit state transitions, fresh-history rules and research limitations.

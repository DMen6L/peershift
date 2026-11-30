# PeerShift execution plan

## Purpose and outcome

PeerShift investigates whether adapting peer exploration when collaboration becomes concentrated and validation progress stalls improves decentralized learning under a consistent communication budget.

The final deliverable is a reproducible research prototype, experiment results, and a report answering the README's detection, mitigation, and reproducibility questions. A useful negative result is acceptable: success means credible evidence, not a guaranteed accuracy improvement.

**Scope revision:** evaluation is confined to learning and collaboration behavior in the single-host MPI simulator. Network testing/validation, heterogeneous network conditions, latency/bandwidth simulation, NetEm and multi-host validation are excluded. MPI remains required for separate client processes and real model messages; local MPI correctness/reference checks support the learning simulator. Existing application-level counts and local runtime remain descriptive metadata. Earlier documents proposing network experiments are historical and do not add completion gates.

## Current baseline

Implemented: runnable `peershift` package and CLI, seeded selection-only simulation, Top-K/random/fixed-exploration policies, bounded histories, entropy/repetition/unique-peer metrics, resolved TOML configuration and JSONL logs. History-based exploration remains a separate primitive. Python 3.12 is the development baseline with a dependency lockfile.

Implemented additionally: minimal IID MNIST training and snapshot aggregation for Top-K, random, and fixed exploration, plus fixed-peer MPI model transport and receiver-side averaging with real messages. Implemented additionally: fixed-quota label-skew partitions for serial/MPI training. Implemented: validation-progress detection, adaptive V1/V2, learned binary selection, utility probes and bounded multi-seed comparisons. Confirmatory learning experiments and final reporting remain pending. Dense distributed discovery is used by the collaboration fixture and MPI training, with selected snapshots reused. Selection-simulator counts and single-process training byte estimates are not network measurements; the MPI demo records actual application payload counts. K is the candidate pool size, not the number of peers selected; see [the K explanation](README.md#what-k-means).

## SONAR core migration progress

The first independent semantic baseline adds deterministic `closest` selection of `num_collaborators` actual peers, `sum_tensor_l2` scoring, and `uniform_self_and_peers` averaging. Existing policies and defaults remain separate baselines. Training logs represent selected peer groups and joint aggregation benefit; exchange counts scale with actual collaborator count. The example is `backend/configs/train_sonar_closest.toml`. This is a serial CPU learning increment; controlled label skew is now supported in both runners; adaptive V1/V2 control is implemented. IID closest-peer training now runs on one MPI rank per client with serial-reference parity. The `mpi-collaborate` fixture runner now supports generalized multi-peer exchange and explicitly counted dense full-snapshot discovery, using the same core selection and merging functions. See [the reimplementation guide](docs/SONAR_REIMPLEMENTATION_GUIDE.md).

## Goals and boundaries

1. Detect persistent concentration together with validation stagnation using local client observations.
2. Compare adaptive exploration against Top-K, uniform random, and fixed exploration under matched training and exchange budgets.
3. Record local execution cost and application-level work/message counts to document fair policy comparisons.
4. Make each reported result reproducible from a configuration, seed, code revision, and saved metrics.

Start with a single dataset, small model, synchronous rounds, and static client membership. A single-process simulator may coordinate execution, but clients must select peers and aggregate locally without a central model aggregator. Asynchronous training, client churn, privacy mechanisms, and production deployment are outside the initial scope. The dashboard under `frontend/` visualizes saved runs and can configure/launch bounded local MPI training through `peershift dashboard`, with 2–6 clients and live completed-round plots. It reuses existing training semantics. Bounded scripted policy comparisons are implemented; final confirmatory learning evaluation remains a separate increment.

**Mandatory distributed execution requirement:** use MPI through `mpi4py`, with one rank per client. Each rank owns its model, optimizer, data partition, peer history, and controller state. Real MPI messages must carry peer model parameters; an in-process loop or containers alone do not satisfy this requirement. The current single-process implementation remains the reference for correctness. Optional MPI dependencies, fixtures and serial/MPI IID/label-skew learning are implemented, including adaptive policies and explicitly counted dense discovery. Multi-host validation is outside scope.

## Milestones and completion gates

### M0 — Establish a runnable foundation

**Status:** implemented and verified.

Tasks:
- Choose one package/import name and replace the placeholder CLI with an experiment entry point.
- Set compatible Python and dependency versions, a lockfile, and documented setup commands.
- Define configuration fields, seeded random generators, client state, policy interface, and metrics output schema.
- Validate selection inputs and define behavior for invalid K, too few clients, and short histories.
- Add focused tests for selection and metrics, including entropy normalization over eligible peers.

Complete when a clean environment can install the project and run deterministic selection tests using documented commands.

### M1 — Build a reproducible peer-selection simulator

**Status:** implemented and verified.

Tasks:
- Simulate configurable clients and rounds with controlled similarity scores and rolling histories.
- Implement Top-K, uniform random, and fixed-probability exploration through the same interface.
- Log client, round, selected peer, selection reason, entropy, repetition, unique peers, seed, and configuration.
- Add scenarios with persistent concentration, changing similarities, and already diverse collaboration.

Complete when identical configurations and seeds reproduce selection logs, self-selection is excluded, and all policies use the same number of peer exchanges. These scenarios validate policy behavior; they do not establish a learning benefit.

### M2 — Implement detection and adaptive recovery

**Implementation:** shared Normal/Exploring/Cooldown controller is integrated into serial/MPI IID and label-skew training. Synthetic and integration verification establish mechanics; thresholds are untuned and policy benefit still requires controlled experiments.

Tasks:
- Specify plateau detection using a rolling validation-loss window, minimum improvement, warmup, and patience.
- Combine sustained concentration with sustained plateau as a warning condition. Treat this as a heuristic, not proof of harmful collapse.
- Implement a controller with normal, exploring, and cooldown states; bounded exploration probability; exploration duration; and explicit recovery rules.
- Log trigger evidence and every state transition.
- Test synthetic loss traces: improvement, plateau, noise, concentration without plateau, and plateau without concentration.

Complete when documented traces produce expected transitions, isolated warnings do not trigger intervention, and exploration ends predictably without rapid oscillation.

### M3 — Demonstrate actual decentralized learning

**Status:** implemented for three image datasets, IID/label-skew and serial/MPI. Bounded multi-seed diagnostics are saved; they are not a final superiority study.

Tasks:
- Choose a small dataset/model pair and define IID and non-IID client partitions.
- Separate local training, validation used by the controller, and held-out test evaluation. Define handling for clients missing particular classes.
- Define the similarity signal, its update frequency, and any extra information exchanges it requires.
- Specify local training steps, model-exchange semantics, local aggregation weights, and synchronous update ordering so execution order does not change results.
- Run all four policies with identical initial models, partitions, local work, and exchanges for each paired seed.
- Keep detection and tuning independent of held-out test outcomes.

Complete when every client trains and aggregates peer models, a small end-to-end experiment is reproducible, and accuracy/loss can be plotted alongside collaboration metrics and controller events.

### M4 — Implement MPI distributed simulation

**Status:** implemented and verified for the single-host MPI simulator. `mpi-demo` and `mpi-collaborate` provide transport/collaboration fixtures. `mpi-train` supports actual learning, all current policies and IID/label-skew partitions, with serial-reference parity. See [MPI transport instructions](docs/MPI_TRANSPORT.md). The requirements below describe the local implementation contract; no multi-host or network-performance validation is a completion gate.

Tasks:
- Add the required MPI execution backend using `mpi4py`, with dependencies in an optional install extra so the single-process reference remains lightweight. Document a supported MPI runtime and launcher. Require the rank count to equal the configured client count; use stable rank-to-client mapping.
- Reuse selection, detection, training, and averaging logic through a separate MPI transport/round coordinator. Each rank trains locally; all ranks finish local training before exchanges use immutable post-training snapshots from that round.
- Transfer selected peers' snapshot parameters through MPI and aggregate only at the receiver, preserving the configured collaborator count (one peer for legacy policies; m peers for closest selection). A rank must serve all incoming requests, including multiple clients selecting the same peer.
- Use a protocol that completes sends/receives without deadlock for cycles, mutual selections, and many-to-one requests; keep snapshot buffers immutable until communication completes. Define mismatched-round detection and job termination behavior.
- Keep peer selection and model aggregation local to each rank. Rank zero may distribute configuration/initial weights and collect logs, but must not average client models or choose all clients' peers. Collectives for synchronization and metadata are permitted.
- Specify how similarity information becomes available across ranks before implementation. Count any discovery messages or additional model transfers separately; the current free access to all models cannot be assumed in MPI or hidden from budget comparisons.
- Record model payload, discovery/control bytes and messages, runtime, and round duration separately. Distinguish application-level payload measurements from wire-level overhead.
- Verify a small multi-rank run on one host against the single-process reference using paired initialization, partitions, minibatches, and policy seeds.
- Treat SONAR as optional: integrate only if it preserves MPI transport and the required learning semantics. Docker Compose may package an MPI deployment later, but does not replace MPI.

Complete when at least three MPI client ranks complete training with actual peer messages, including local cyclic, many-to-one, zero-incoming, and large-payload correctness checks with timeouts to detect hangs, auditable application-level counts, and reproducible per-client outputs. Verify selections and model updates against the single-process reference with documented floating-point tolerances. Deliver local MPI launch instructions.

See the [MPI requirements review](docs/research/2026-11-06-mpi-requirements.md) for official communication references and protocol questions to resolve before implementation.

### M5 — Run controlled learning experiments

**Status:** partial. Three bounded comparative/diagnostic rounds supply local learning, controller and payload evidence. Confirmatory learning evaluation and signal/dose ablations remain pending.

Tasks:
- Freeze baseline settings and a modest adaptive-parameter tuning budget before the final evaluation.
- Evaluate baseline and adaptive policies on IID and non-IID partitions in the single-host MPI simulator.
- Use a proposed minimum of five paired seeds, adjusting the experiment size after pilot runtime measurements.
- Run ablations: concentration-only trigger, plateau-only trigger, and the combined trigger. Use these to assess whether combining signals adds value.
- Save raw per-client data and report aggregate results with uncertainty and client-level variation.

Complete when the planned matrix is collected or omissions are documented, comparisons use matched exchange budgets, and similarity/monitoring traffic is included in communication cost.

### M6 — Deliver the research artifact

**Status:** partial. Saved protocols, raw runs, reports and figures exist; independent reproduction of the final artifact and course-report completion remain pending.

Tasks:
- Produce learning curves, collaboration graphs, diversity traces, controller-event plots, and accuracy-versus-wall-time/bytes comparisons.
- Answer each research question with evidence, limitations, and failure cases.
- Document exact reproduction commands, configurations, environment, seed list, and code revision.
- Prepare the course report and a small demonstration configuration.

Complete when another team member can reproduce a representative experiment and regenerate the main figures from saved results.

## Experimental contract

| Area | Planned rule |
| --- | --- |
| Policies | Top-K pool selection; uniform random; fixed exploration; adaptive exploration |
| Fairness | Same initial weights, partitions, local steps, exchange count, and paired seeds |
| Learning outcomes | Held-out test accuracy/loss; validation trajectories; per-client distribution |
| Collaboration outcomes | Rolling entropy, repetition, unique peers, and controller events |
| Execution metadata | Application-level bytes/messages, local runtime, round duration, and time to a predeclared learning target if reached |
| Detector evaluation | Trigger timing on controlled traces; downstream learning outcomes and ablations in real training |
| Tuning | Validation-only tuning with a declared budget; test results reserved for final evaluation |
| Interpretation | Increased diversity alone is not evidence of improved learning; report null and adverse results |

Equal exchanges do not imply equal bytes or wall-clock time. Report those costs separately, including policy-specific metadata. Real-training runs have no automatic ground-truth label for collapse, so do not claim detector precision/recall without an independently justified labeling procedure.

## Approved incremental execution order

1. **Implemented foundation:** deterministic Top-K selection simulation. Preserve existing selection and metrics; add seeded randomness, bounded histories, TOML configuration, JSONL logs, and focused tests. No policy registry or ML dependencies.
2. **Implemented:** uniform-random and fixed exploration outside the Top-K pool. The existing history-based exploration primitive remains distinct.
3. **Implemented:** configurable PyTorch image gossip learning, identical initialization, fixed local steps, IID/label-skew partitions and paired policy diagnostics on three compatible datasets.
4. **Implemented:** synthetic detector tests and V1/V2 Normal/Exploring/Cooldown control requiring concentration AND insufficient validation progress. Thresholds remain experimental. A separately named learned binary policy uses observed validation rewards instead of the joint-warning gate.
5. **Implemented local MPI execution:** one rank per client, real model messages, receiver-local aggregation and serial-reference parity for current policies. Bounded adaptive-policy comparisons are saved; final confirmatory learning evaluation remains pending. SONAR is optional and must preserve MPI execution.

For gossip learning, all clients train before selection/exchange. Aggregate receiver-side from immutable post-training snapshots, with default weights 0.5 own and 0.5 selected peer. The selected peer is not automatically updated. Use replaceable negative flattened-parameter distance initially. Keep training, controller-validation, and test data separate.

These increments supersede the earlier milestone numbering as the execution order. Future milestones are documentation only until separately requested. No calendar commitment is assumed.

## Run and verification instructions

Use [backend instructions](backend/README.md) for simulator/serial commands and dependency setup, [the MPI guide](docs/MPI_TRANSPORT.md) for distributed execution and strict verification, and [the non-IID guide](docs/NON_IID_DATA.md) for controlled label-skew experiments. Detailed commands and artifact definitions live in those guides to avoid divergent copies in the roadmap.

## MPI training verification refinements

IID MPI training now records per-phase timing, algorithm-round duration through diagnostic logging/completion, and slowest-rank round summaries. The manifest identifies dirty source checkouts and fingerprints package Python files. Small integration checks include delayed training ranks and selecting all eligible peers while preserving serial parity and actual discovery accounting. These refinements do not add new policies, datasets or deployment targets.

## Controlled non-IID training

Use `partition="label_skew"` with `labels_per_client` to assign fixed-size class-restricted training and validation sets. Both serial and MPI runners support all four baseline policies plus adaptive exploration. The shared example is `backend/configs/train_label_skew.toml`; IID remains the default. See [non-IID data instructions](docs/NON_IID_DATA.md) for the allocator, coverage checks, artifacts and verification.

## Adaptive PeerShift policy

`policy="adaptive"` combines persistent concentration with insufficient local validation improvement, temporarily explores outside Top-K, then cools down. It uses existing neural-network training and one collaborator in both serial/MPI runners. See [adaptive exploration instructions](docs/ADAPTIVE_EXPLORATION.md) for matched example configs, untuned thresholds, state timing, logs and testing. Held-out test results never enter decisions.

## Selectable Adaptive V2

V1 (`adaptive`) is preserved alongside the experimental `adaptive_v2` policy. V2 freezes a bounded exploration probability/duration from the trigger's entropy/progress margins, keeps existing observation separation and one-peer budgets, and records episode horizons/outcomes without reward feedback. Serial/MPI IID/non-IID paths and the dashboard support both versions. Saved-run comparisons verify shared settings/provenance/partitions/budgets when available and remain descriptive. Bounded multi-seed diagnostics are saved. Confirmatory evaluation, tuning and probability-only/duration-only ablations remain future work; neither version is declared superior.

## First comparative round

The requested first round extends compatible datasets to Fashion-MNIST and Kuzushiji-MNIST and evaluates them separately alongside MNIST, using fixed model/preprocessing and IID/label-skew partitions. The frozen pilot protocol uses four MPI clients, K=2, one actual collaborator, six policies and five paired seeds, without held-out-test tuning. Results, paired differences and limitations live in `docs/reports/FIRST_ROUND.md`; raw configurations/logs remain under the ignored run root. Small-subset pilot results do not establish ground-truth collapse detection.

The follow-up [Second Round](docs/reports/SECOND_ROUND.md) completed 207 bounded label-skew MPI runs on the same three datasets, using fresh seeds 101/202/303, four or six clients and varying K. It preserved the First Round engine/defaults and audited Top-K shadow warnings, live V1/V2 behavior, exact full-pool controls and validation-only paired outcomes. K=2 exposes substantially more concentration warnings with six clients, while exploration can improve or worsen local validation loss. This advances mechanism evaluation, not detector precision/recall or policy-superiority claims. A proposed next research increment is matched pre-trigger intervention/control branches; implementation and entropy recalibration remain future work.

## Immediate utility and optional learned binary selection

The next increment adds opt-in same-snapshot Top-K/outside-pool validation probes without live feedback or RNG changes, and experimental `adaptive_bandit` selection using per-client LinUCB heads. The learned method uses actual chosen-merge validation gain, recorded branch/peer probabilities, warmup/full-pool handling and one-round outside actions followed by cooldown/fresh windows. It changes gating and dose as well as learning, so its comparison does not isolate the learned component. V1/V2 remain frozen semantic baselines; warning thresholds are not silently retuned.

[Third Round](docs/reports/THIRD_ROUND.md) records a frozen 72-job, three-dataset, K1/K2, three-fresh-seed comparison. Utility calibration describes sampled immediate action outcomes, not harmful-collapse precision/recall or long-term recovery. Remaining research includes fixed-dose/no-learning controls, broader validation objectives, longer-horizon simulator forks and confirmatory learning evaluation. Network experiments are excluded from current scope. A learned selector is optional to final delivery.

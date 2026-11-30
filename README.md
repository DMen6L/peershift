# PeerShift

**Adaptive Peer Exploration for Decentralized Learning**

PeerShift is a research project developed for the Parallel and Distributed Computing course (Group 104).

The project investigates **collaborator collapse** in decentralized machine learning, where clients repeatedly select a limited group of peers for collaboration. While selecting similar peers can improve learning, excessive concentration may reduce collaboration diversity and potentially harm model generalization.

PeerShift aims to detect potentially harmful collaboration patterns and dynamically introduce alternative peers when needed.

## Objectives

The project focuses on three research questions:

1. **Detection:** Can peer-selection history and stagnating validation performance identify harmful collaboration concentration?
2. **Mitigation:** Can adaptive peer exploration improve model generalization compared with similarity-based selection and fixed exploration?
3. **Reproducibility:** Can policies be compared fairly using saved configurations, paired seeds, and matched training/exchange budgets?

Evaluation uses the single-host MPI simulator and focuses on learning outcomes, collaboration patterns, and local execution costs. **Network testing and validation, latency/bandwidth simulation, and multi-host validation are outside the project scope.** MPI remains the execution backend for separate client processes and real model messages. Existing application-level message/payload counts are descriptive run metadata. Earlier reports and research notes proposing network experiments do not add current completion requirements.

## Proposed Architecture

The intended system consists of multiple decentralized clients. Each client maintains its own model and training data, selects collaborators, exchanges model updates, and performs local aggregation.

PeerShift introduces two additional components:

- **Collapse Detector:** Monitors collaboration diversity, peer repetition, and validation progress.
- **Exploration Controller:** Temporarily increases the probability of selecting new peers when sustained warning conditions are detected.

The final implementation will evaluate these components within a decentralized training environment.

**Required execution model: MPI.** The distributed simulator must use `mpi4py`, with one MPI process (rank) per client and actual model-parameter messages between peers. Each rank owns its model, optimizer, data partition, and selection history, and performs receiver-side aggregation locally. The existing single-process simulator remains the correctness reference. Fixed-peer MPI transport and dense discovery with local closest-peer collaboration are implemented as fixtures; IID training with Top-K, random, fixed exploration and closest selection is integrated through `mpi-train`.

## Technologies

- Python — Core implementation
- PyTorch — Implemented CPU learning framework
- MPI / mpi4py — Implemented IID training with all four baseline policies plus adaptive exploration and model transport
- SONAR — Optional integration, only if compatible with the required MPI execution model
- Docker Compose — Optional later packaging for MPI clients
- Matplotlib / NetworkX — Experimental visualization

## Current Progress

**Stage: single-host MPI learning, adaptive-policy experiments and intervention-utility diagnostics**

Implemented:
- Configurable deterministic selection simulation with rolling histories and JSONL logs
- Basic similarity-based Top-K peer selection
- Selection of peers outside recent collaboration history
- Normalized peer entropy calculation
- Consecutive peer repetition measurement

The learning and controller implementations build on these deterministic selection/metrics foundations.

Serial and MPI learners support MNIST, Fashion-MNIST and KMNIST, IID or controlled label-skew partitions, four baseline policies and adaptive V1/V2. Three comparative/diagnostic rounds are saved. Optional same-snapshot utility probes and an experimental learned binary selector are implemented; confirmatory learning evaluation and the final course report remain pending.

## Roadmap

See [PROJECT_PLAN.md](PROJECT_PLAN.md) for execution milestones, completion gates, experiment rules, and a proposed schedule.

See [the SONAR reimplementation guide](docs/SONAR_REIMPLEMENTATION_GUIDE.md) for the core architecture, verified upstream semantics, and implementation contracts for rebuilding those ideas independently in PeerShift.

- [x] Define research questions and experimental methodology
- [x] Initialize project repository
- [x] Implement initial peer-selection functions
- [x] Implement basic collaboration metrics
- [x] Build a reproducible multi-client simulation
- [x] Implement validation-progress detection with explicit heuristic thresholds
- [x] Implement rule-based adaptive exploration and cooldown
- [x] Implement MPI model-transport demo with one process per client and real peer messages
- [x] Integrate IID closest-peer training with MPI
- [x] Extend MPI training to Top-K, random and fixed exploration
- [ ] Evaluate optional framework integration compatible with MPI (optional; not a completion blocker)
- [x] Run bounded multi-client training experiments and save paired results
- [x] Collect pilot learning/diversity results and application-level communication measurements
- [ ] Complete confirmatory learning evaluation and the final course report

## Evaluation Plan

PeerShift will compare similarity-based Top-K selection, uniform random selection, fixed exploration, and adaptive exploration.

Evaluation will include:

- Model accuracy and validation loss
- Peer entropy and collaboration repetition
- Number of unique collaborators
- Local runtime and recorded application-level work/message counts

Experiments will use reproducible configurations and consistent communication budgets.

## Research References

1. Yuan et al. (2026). *SONAR: Benchmarking Topology and Collaboration in Decentralized Learning.*
2. Cox et al. (2026). *Dynamic Topology Optimization for Non-IID Data in Decentralized Learning (Morph).*
3. Masmoudi and Jaafar (2024). *OCD-FL: A Novel Communication-Efficient Peer Selection-based Decentralized Federated Learning.*

## Project Status

PeerShift is currently under active development. Initial implementations are prototypes intended to support subsequent distributed learning experiments.

Run instructions are in [backend/README.md](backend/README.md). Selection simulation, serial/MPI learning and experimental adaptive policies are implemented; broader scientific validation and final reporting remain pending.

## What K means

For Top-K, fixed exploration, adaptive V1/V2 and the learned binary selector, **K is the number of most-similar peers in the normal candidate pool**. The client samples **one actual collaborator** per round. Similarity is recomputed from the current model snapshots, so pool membership can change over time.

With six clients, each client has five eligible peers:

| K | Normal selection | Peers outside the pool |
| --- | --- | --- |
| 1 | The currently most-similar peer | 4 |
| 2 | One of the two most-similar peers, uniformly | 3 |
| 5 | One of all five eligible peers, uniformly | 0; outside-pool exploration is unavailable |

V1/V2 normally use this pool and may temporarily explore outside it after their warning rule fires. The learned policy learns an inside/outside choice once ready. Uniform-random selection ignores K; `closest` uses the separate `num_collaborators` setting to select multiple actual peers.

K changes the baseline as well as the exploration opportunity. K=1 can repeatedly expose a client to one similar collaborator, leaving more room for exploration to add useful information. K=2 already allows collaboration with two similar peers over successive rounds; an outside merge can instead disrupt useful specialization, particularly with label-skew data. These are plausible explanations, not established causes. Small pools also naturally create concentrated histories, so concentration alone does not establish harmful collapse.

In [Third Round](docs/reports/THIRD_ROUND.md), the learned selector had lower mean local-validation loss than same-K Top-K on all three datasets at K=1 (6/9 seed pairs improved), and higher loss at K=2 (0/9 improved). This does not establish that K=1 or adaptive selection is universally best. An improvement over restrictive K=1 Top-K also does not prove an advantage over a well-chosen larger Top-K pool. Learning claims require strong baselines and fresh evaluation; current results are small validation-based diagnostics.

## Running PeerShift

The [local experiment dashboard](frontend/README.md) displays configuration, collaborator counts, learning/diversity plots, adaptive timelines, and descriptive findings. Start `uv run --project backend --extra learning --extra mpi peershift dashboard`, open http://127.0.0.1:8000, and configure a small MPI experiment with **2–6 clients**, a seed, rounds, policy and IID/label-skew MNIST. Completed rounds update live. Cached MNIST and an installed MPI runtime are required; see the dashboard setup instructions. Manual imports and the clearly labelled synthetic demo remain available, including through the standalone static viewer.

[Backend setup and commands](backend/README.md) cover the dependency-free selector simulator and serial MNIST training. Learning supports all four baseline policies plus adaptive exploration with IID or controlled label-skew data.

| Command | Purpose | Instructions |
| --- | --- | --- |
| `simulate` | Seeded artificial-score selection without model training | [Selection simulator](backend/README.md) |
| `train` | Single-process learning and correctness reference | [Serial training](backend/README.md#minimal-iid-gossip-learning) |
| `mpi-demo` | Known-model transport fixtures | [MPI transport](docs/MPI_TRANSPORT.md) |
| `mpi-collaborate` | Distributed fixture selection and merging | [Core collaboration](docs/MPI_TRANSPORT.md#multi-peer-core-collaboration) |
| `mpi-train` | Distributed learning with all current policies | [MPI training](docs/MPI_TRANSPORT.md#iid-training-across-mpi-ranks) |

Training outputs include selections, validation/test evaluations, immediate aggregation benefit and saved configuration/partitions. The [non-IID guide](docs/NON_IID_DATA.md) explains class supports and metadata checks. The [MPI guide](docs/MPI_TRANSPORT.md) defines measured payloads, timing boundaries and provenance; serial payload figures remain estimates.

## MPI model transport demo

The first MPI increment runs separate client processes exchanging frozen MLP parameters and averaging locally, without training or MNIST. See [MPI_TRANSPORT.md](docs/MPI_TRANSPORT.md) for install/run commands, fixture patterns, communication accounting, protocol limits and tests. This is a partial M4 implementation; the fixtures isolate transport behavior; the `mpi-train` command now integrates IID closest-peer training.

## SONAR-style core baseline

The independent SONAR migration now includes `closest` selection of multiple actual collaborators, summed tensor-L2 distance, and equal self-plus-peers model averaging. Run the training command with `backend/configs/train_sonar_closest.toml`; see [backend instructions](backend/README.md#sonar-style-closest-collaborators) for settings and multi-peer diagnostics. Existing Top-K pool sampling, random and fixed exploration remain available with their original defaults. This serial baseline remains the correctness reference; the separate `mpi-train` command connects IID closest-peer learning to MPI. SONAR's heterogeneous experiments are not reproduced.

## MPI core collaboration

The `mpi-collaborate` command runs independent ranks using multi-peer transfers, dense frozen-model discovery, closest selection and receiver-local aggregation. It reuses discovered snapshots and counts discovery traffic separately from selected model contributions. This is a seeded fixture simulation without training; see [MPI launch instructions](docs/MPI_TRANSPORT.md#multi-peer-core-collaboration) for the four-client example, outputs and limitations. IID training with all four baseline policies plus adaptive exploration is available through `mpi-train`; see the training section of the MPI guide.

## IID MPI training

The `mpi-train` command connects actual MNIST local training to MPI discovery and receiver-local merging, with one client per process and identical initial weights. Profiles are available for closest, Top-K, random and fixed exploration, with both distance metrics and aggregation rules supported. See [MPI training instructions](docs/MPI_TRANSPORT.md#iid-training-across-mpi-ranks) and `backend/configs/train_mpi_closest.toml` for the small three-client run. Controlled label-skew data is implemented; rule-based adaptive exploration is available; an experimental learned binary policy is also available; its benefit remains a research question.

## Controlled non-IID training

Use `partition="label_skew"` with `labels_per_client` to assign fixed-size class-restricted training and validation sets. Both serial and MPI runners support all four baseline policies plus adaptive exploration. The shared example is `backend/configs/train_label_skew.toml`; IID remains the default. See [non-IID data instructions](docs/NON_IID_DATA.md) for the allocator, coverage checks, artifacts and verification.

## Adaptive PeerShift policy

`policy="adaptive"` combines persistent concentration with insufficient local validation improvement, temporarily explores outside Top-K, then cools down. It uses existing neural-network training and one collaborator in both serial/MPI runners. See [adaptive exploration instructions](docs/ADAPTIVE_EXPLORATION.md) for matched example configs, untuned thresholds, state timing, logs and testing. Held-out test results never enter decisions.

## Adaptive controller versions

The original `adaptive` policy remains selectable as V1. `adaptive_v2` shares its joint warning and state machine, with bounded probability/duration chosen once per episode from trigger margins. Both work in serial/MPI IID and label-skew training. The dashboard can pin a finished run and compare another run's results, checking settings, saved partitions, provenance and work budgets. V2 is an untuned rule-based variant; improvement over V1 remains an experimental question. See [version details and comparison instructions](docs/ADAPTIVE_EXPLORATION.md#adaptive-v2-variable-episode-sizing).

## First Round experiments and datasets

MNIST, Fashion-MNIST, and Kuzushiji-MNIST are supported by the same 28×28, ten-class MLP in serial/MPI training and the dashboard. Choose `mnist`, `fashion_mnist`, or `kmnist`; prepare caches explicitly using [the dataset setup instructions](frontend/README.md#additional-datasets). The bounded first comparative round is reproduced with `scripts/first_round.py`; its protocol and raw artifacts are saved under `backend/runs/first-round-2026-11-30/`. See [First Round](docs/reports/FIRST_ROUND.md) for results and comparison limits.

The [Second Round diagnostic](docs/reports/SECOND_ROUND.md) varies client count and Top-K size across 207 short MPI runs with three fresh seeds. It compares controller warnings, V1/V2 interventions and local validation outcomes without changing the algorithms or ranking held-out test results. Saved plots and tables show strong sensitivity to the peer pool, with both benefits and harms from exploration; warnings are not validated harmful-collapse labels.

## Intervention utility and experimental learned selection

`utility_probe_interval` enables paired inside/outside merge diagnostics on frozen snapshots without changing the live trajectory. The optional `adaptive_bandit` policy learns a binary pool choice from actual local-validation rewards, with independent per-rank models/randomness and recorded probabilities. V1/V2 remain available. See [the implementation guide](docs/UTILITY_AND_LEARNED_SELECTION.md) and [Third Round](docs/reports/THIRD_ROUND.md) for the bounded comparison, costs and limitations. A learned selector is optional to the research deliverable and is not presumed superior.

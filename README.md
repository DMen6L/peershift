# PeerShift

**Adaptive Peer Exploration for Decentralized Learning**

PeerShift is a research project developed for the Parallel and Distributed Computing course (Group 104).

The project investigates **collaborator collapse** in decentralized machine learning, where clients repeatedly select a limited group of peers for collaboration. While selecting similar peers can improve learning, excessive concentration may reduce collaboration diversity and potentially harm model generalization.

PeerShift aims to detect potentially harmful collaboration patterns and dynamically introduce alternative peers when needed.

## Objectives

The project focuses on three research questions:

1. **Detection:** Can peer-selection history and stagnating validation performance identify harmful collaboration concentration?
2. **Mitigation:** Can adaptive peer exploration improve model generalization compared with similarity-based selection and fixed exploration?
3. **Systems cost:** How do network latency and bandwidth differences affect the effectiveness and overhead of peer exploration?

## Proposed Architecture

The intended system consists of multiple decentralized clients. Each client maintains its own model and training data, selects collaborators, exchanges model updates, and performs local aggregation.

PeerShift introduces two additional components:

- **Collapse Detector:** Monitors collaboration diversity, peer repetition, and validation progress.
- **Exploration Controller:** Temporarily increases the probability of selecting new peers when sustained warning conditions are detected.

The final implementation will evaluate these components within a decentralized training environment.

**Required future execution model: MPI.** The distributed simulator must use `mpi4py`, with one MPI process (rank) per client and actual model-parameter messages between peers. Each rank owns its model, optimizer, data partition, and selection history, and performs receiver-side aggregation locally. The existing single-process simulator remains the correctness reference. Fixed-peer MPI transport and dense discovery with local closest-peer collaboration are implemented as fixtures; IID training with Top-K, random, fixed exploration and closest selection is integrated through `mpi-train`.

## Technologies

- Python — Core implementation
- PyTorch — Implemented CPU learning framework
- MPI / mpi4py — Implemented IID training with all four baseline policies plus adaptive exploration and model transport
- SONAR — Optional integration, only if compatible with the required MPI execution model
- Docker Compose — Optional later packaging for MPI clients
- Linux NetEm — Planned network latency and bandwidth simulation
- Matplotlib / NetworkX — Experimental visualization

## Current Progress

**Stage: IID and Controlled Non-IID Training with Serial/MPI Reference Parity**

Implemented:
- Configurable deterministic selection simulation with rolling histories and JSONL logs
- Basic similarity-based Top-K peer selection
- Selection of peers outside recent collaboration history
- Normalized peer entropy calculation
- Consecutive peer repetition measurement

These functions provide the foundation for future collapse detection and adaptive peer-selection experiments.

Single-process MNIST gossip learning is implemented for IID Top-K, random, and fixed-exploration experiments. MPI ranks can exchange models using fixed patterns or discover all frozen models and select closest collaborators locally. MPI ranks can train IID or controlled label-skew MNIST through `mpi-train`; rule-based adaptive exploration is now implemented; controlled research evaluation remains pending.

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
- [ ] Evaluate optional framework integration compatible with MPI
- [ ] Run multi-client training experiments
- [ ] Simulate heterogeneous network conditions
- [ ] Evaluate accuracy, collaboration diversity, and communication overhead

## Evaluation Plan

PeerShift will compare similarity-based Top-K selection, uniform random selection, fixed exploration, and adaptive exploration.

Evaluation will include:

- Model accuracy and validation loss
- Peer entropy and collaboration repetition
- Number of unique collaborators
- Communication overhead and runtime
- Performance under different network conditions

Experiments will use reproducible configurations and consistent communication budgets.

## Research References

1. Yuan et al. (2026). *SONAR: Benchmarking Topology and Collaboration in Decentralized Learning.*
2. Cox et al. (2026). *Dynamic Topology Optimization for Non-IID Data in Decentralized Learning (Morph).*
3. Masmoudi and Jaafar (2024). *OCD-FL: A Novel Communication-Efficient Peer Selection-based Decentralized Federated Learning.*

## Project Status

PeerShift is currently under active development. Initial implementations are prototypes intended to support subsequent distributed learning experiments.

Run instructions are in [backend/README.md](backend/README.md). Selection simulation and minimal IID gossip learning are implemented; later milestones remain future work.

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

The `mpi-train` command connects actual MNIST local training to MPI discovery and receiver-local merging, with one client per process and identical initial weights. Profiles are available for closest, Top-K, random and fixed exploration, with both distance metrics and aggregation rules supported. See [MPI training instructions](docs/MPI_TRANSPORT.md#iid-training-across-mpi-ranks) and `backend/configs/train_mpi_closest.toml` for the small three-client run. Controlled label-skew data is implemented; rule-based adaptive exploration is available; learned controllers remain a separate research direction.

## Controlled non-IID training

Use `partition="label_skew"` with `labels_per_client` to assign fixed-size class-restricted training and validation sets. Both serial and MPI runners support all four baseline policies plus adaptive exploration. The shared example is `backend/configs/train_label_skew.toml`; IID remains the default. See [non-IID data instructions](docs/NON_IID_DATA.md) for the allocator, coverage checks, artifacts and verification.

## Adaptive PeerShift policy

`policy="adaptive"` combines persistent concentration with insufficient local validation improvement, temporarily explores outside Top-K, then cools down. It uses existing neural-network training and one collaborator in both serial/MPI runners. See [adaptive exploration instructions](docs/ADAPTIVE_EXPLORATION.md) for matched example configs, untuned thresholds, state timing, logs and testing. Held-out test results never enter decisions.

## Adaptive controller versions

The original `adaptive` policy remains selectable as V1. `adaptive_v2` shares its joint warning and state machine, with bounded probability/duration chosen once per episode from trigger margins. Both work in serial/MPI IID and label-skew training. The dashboard can pin a finished run and compare another run's results, checking settings, saved partitions, provenance and work budgets. V2 is an untuned rule-based variant; improvement over V1 remains an experimental question. See [version details and comparison instructions](docs/ADAPTIVE_EXPLORATION.md#adaptive-v2-variable-episode-sizing).

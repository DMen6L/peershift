# Controlled non-IID MNIST data

PeerShift supports `partition="iid"` (the default) and `partition="label_skew"` in both `train` and `mpi-train`, for all four current selection policies. This feature changes training/validation allocation, using the existing models, local training, snapshot exchange, receiver-side averaging and evaluation.

The first non-IID mode is a fixed-quota, support-restricted allocation. It is not Dirichlet sampling or a reproduction of the canonical sorted-shard benchmark. Clients keep the same configured training and validation sample counts, while receiving selected digit classes.

## Small serial and MPI examples

From the repository root, install the existing extras and use fresh output directories:

```sh
uv sync --project backend --extra learning --extra mpi --locked
serial_output=$(mktemp -d /tmp/peershift-skew-serial.XXXXXX)
uv run --project backend --extra learning peershift train \
  --config backend/configs/train_label_skew.toml --output "$serial_output" --download
mpi_output=$(mktemp -d /tmp/peershift-skew-mpi.XXXXXX)
mpiexec -n 3 backend/.venv/bin/python -m peershift mpi-train \
  --config backend/configs/train_label_skew.toml --output "$mpi_output"
cat "$mpi_output/summary.txt"
```

The serial command can download missing MNIST files. Omit `--download` once cached. MPI also supports that flag, with only rank zero downloading. MPI runtime/shared-cache/shared-output requirements remain those in [the MPI guide](MPI_TRANSPORT.md). Generated results belong in temporary or ignored output directories.

The example uses three clients, four supported labels per client, 64 training and 16 validation examples per client, three rounds and two local steps per round. All ten digits appear somewhere in the network. The default policy is `closest` with one collaborator, summed tensor-L2 and uniform self/peer averaging. Copy the configuration and change `policy` to `top_k`, `random` or `fixed_exploration`; use valid K (e.g. `k=1` for three clients), and set `exploration_probability` when needed. Keep all other settings matched for policy comparisons. Only closest supports multiple collaborators.

## Allocation contract

- `labels_per_client` is an integer from 1 through 10; default 2. For label skew, both `train_per_client` and `validation_per_client` must be at least that large, ensuring every supported label appears in both splits. In IID mode this option does not affect allocation.
- The allocator shuffles the fixed MNIST vocabulary 0..9 using `Random(f'{seed}:label_support')`. Client i receives L cyclic consecutive entries starting at slot i×L. Each support contains L distinct labels; supports can overlap between clients.
- For each split, `divmod(split_size, L)` allocates equal base quotas with the remainder assigned to the first labels in that ordered support. Exact sizes and matching supports are guaranteed. Train and validation proportions can differ slightly when their counts are not divisible by L.
- Aggregate demand for every class is checked against available examples before allocation. Per-class pools use independent `seed:label_samples:label` shuffles. Allocation takes unused indices from these pools; per-client split order uses `seed:label_split:client:split`. There is no duplication, truncation, hidden support change or retry loop. Infeasible quotas produce a clear error; reduce budgets or change support settings/seed.
- Local train/validation sets are disjoint, and no training-pool example is shared across clients. Held-out test selection retains the existing official-test indices and `seed:test` shuffle; it is independent of label allocation and never influences peer choices.

Global class coverage is complete exactly when `num_clients × labels_per_client >= 10`. A three-client/two-label run covers only six classes, and still evaluates on the common held-out test subset: interpret such results with its recorded missing classes. The example uses L=4 to avoid that limitation. With L=10 each client is near class-balanced rather than strongly label-skewed; the recorded histograms describe the actual allocation.

This method can also change the aggregate label mixture compared with a random IID subset. Fixed sample budgets isolate quantity differences, but do not by themselves guarantee identical network-wide class totals across IID/non-IID regimes. Report those histograms and keep policy comparisons on exactly the same saved partition. Local validation measures the receiver's assigned distribution; broader test performance can move differently. Diversity and a short run do not establish harmful collapse or policy superiority.

## Artifacts and label metadata

`config.toml` saves the method and L. Both runners write the same `partitions.json`:

- Existing `train` and `validation` indices for each client, plus unchanged held-out `test` indices.
- Each label-skew client's `label_support`, `train_label_counts`, `validation_label_counts` (all ten digits, including zeros) and `label_assignment_sha256`.
- `partition_info`: allocator version, seed, shuffled vocabulary, available class counts, represented/missing classes and coverage status.

The digest covers ordered `(index,label)` pairs in both local splits, so swapping labels while retaining a histogram is detectable. MPI rank zero creates the assignment once and broadcasts the manifest; each rank validates its assigned labels, histograms and support against its local metadata before training. This verifies assigned labels, not image contents; a common cached dataset remains a single-host assumption.

MNIST exposes labels through `.targets`. Offline fixtures can use `TensorDataset`'s label tensor, and custom datasets may expose valid `.targets` metadata. Labels must be a one-dimensional, dataset-length integer sequence in 0..9 on CPU. The allocator never scans image samples or applies transforms; missing/invalid metadata is rejected. The IID path never requests label metadata and preserves its old index assignment and data-access behavior. Resolved configs gain the new default parameter, and manifests/summaries identify the partition; existing model/selection/evaluation behavior for IID remains unchanged.

Summaries expose the method and coverage. Learning records keep their current scalar-peer or closest-peer schemas. Training steps, initial weights, model sizes, collaborator budgets and dense MPI discovery rules are unchanged: R×N aggregation events, R×N×local_steps total optimizer steps, R×N(N−1) discovery transfers, and R×N×m selected contributions with zero retransmission.

## Verification and remaining work

Use the existing standard and strict learning/MPI test commands. Focused tests check fixed quotas, reproducibility, coverage, exact histograms, no overlap, insufficient class capacity, malformed labels, safe metadata access, per-index label mismatch detection, actual sample reads and persistent minibatches. Small real-rank fixtures compare all four policies' serial/MPI records and complete final tensors under the existing 1e-6 tolerances. Collective failure tests enforce launcher timeouts.

Dirichlet mixtures, quantity skew, additional datasets, adaptive collapse detection and multi-host deployment remain separate increments. This feature establishes a reproducible heterogeneous-data condition; learning conclusions require controlled paired experiments.

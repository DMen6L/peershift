# PeerShift experiment explorer

A local dashboard for saved PeerShift runs and small MPI experiments. No frontend build or npm installation is required. Manual file imports stay in browser memory. The optional local service launches training and saves its results on this computer.

## Configure and run MPI training

From the source repository root, install the existing optional dependencies in a compatible MPI environment:

```sh
uv sync --project backend --extra learning --extra mpi --locked
uv run --project backend --extra learning --extra mpi peershift dashboard
```

Open **http://127.0.0.1:8000**. Use **New experiment** to choose seed, **2–6 clients**, **1–100 rounds**, policy and IID/label-skew distribution. K controls the candidate pool for Top-K/fixed/adaptive; closest alone supports multiple actual collaborators. Random and closest do not use K. The dataset is MNIST; the compact model/data/training budget and controller defaults are displayed and fixed for this increment. The client limit applies to dashboard launches, not existing CLI commands or imported runs.

The service requires cached MNIST. If it is missing, explicitly download it once:

```sh
uv run --project backend --extra learning python -c "from torchvision.datasets import MNIST; MNIST('backend/data', train=True, download=True); MNIST('backend/data', train=False, download=True)"
```

The service never installs dependencies or downloads datasets. Missing setup and MPI process failures appear in status/output. Runs have a 15-minute timeout; cancellation and orderly shutdown terminate the owned MPI process group. macOS/Linux POSIX execution and a source checkout containing `frontend/` are required.

One job runs at a time. Results are saved under ignored `backend/runs/dashboard/<job-id>/`: submitted `config.toml`, `job.json`, `process.log`, and the standard MPI artifacts under `results/`. Use `--output-root <directory>` or `--port <port>` to change service options. A store lock prevents two services from managing the same output directory. Full process output is saved on disk; the browser shows only the last 16 KiB. Stop the service with Ctrl+C.

The page polls every second, exposes only contiguous rounds with complete per-client selection/evaluation/aggregation/controller records, and preserves your client filter as plots update. Initial evaluations can appear before the first completed round. A completed run loads its final summary; failed/cancelled runs retain available completed rounds. Switching to the demo or importing files pauses the live plot view without cancelling training. Select a saved local experiment to resume viewing it.

Refresh reconnects to the running/latest saved job. Server restart marks unfinished previous jobs interrupted and does not adopt their old process IDs. After an ungraceful server kill, confirm any surviving MPI processes have stopped before launching another service; fault recovery is not provided.

The loopback API uses same-origin/token checks and accepts only the listed form settings, not commands or paths. It provides `GET /api/session`, `GET/POST /api/runs`, `GET /api/runs/<id>` (status plus saved-file snapshot), and `POST /api/runs/<id>/cancel`. Do not expose this development service through a public proxy.

## View saved files without the service

From the repository root:

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory frontend
```

Open **http://127.0.0.1:8000**. Click **Open result folder**, then choose the output directory produced by `peershift simulate`, `peershift train`, or `peershift mpi-train`. Use **Choose individual files instead** if your browser does not offer folder selection. Choose one run at a time; selecting a parent directory containing several runs is not supported. Keep this server bound to localhost; it serves frontend assets only.

Required files: `config.toml` and `selections.jsonl`. Optional files add information:

| File | Display |
| --- | --- |
| `evaluations.jsonl` | Initial/post-round test accuracy and local validation loss |
| `controller.jsonl` | Normal/Exploring/Cooldown timeline and trigger count |
| `aggregation.jsonl` | Available immediate validation-benefit records |
| `summary.json` | Saved work, communication counts, payload estimates, runtime |
| `manifest.json` | Saved provenance and execution details |

Rank-local checkpoints, dataset files, and unrelated files are ignored without reading their contents. Root-level `exchanges.jsonl` is recognized as MPI execution evidence. It does not create new measurements. Training logs may be large; imports are limited to 50 MiB per file, 100 MiB combined, 100 clients and 100,000 rounds.

The client selector filters plots, collaboration rows, and findings. Configuration and the **whole-run** budget panel remain global. Means use available client records; the data table/export includes contributing-client counts. Initial evaluations appear at round −1. Missing metrics show as unavailable, never fabricated zeroes. The configuration parser supports PeerShift's saved flat scalar TOML, not arbitrary TOML tables or arrays.

Plots show test accuracy, validation loss, public telemetry entropy, a directed collaborator-count matrix, and adaptive state timelines. Hover points/cells for values; expand the data table for a text alternative. Long curves are sampled to at most roughly 600 points, timelines are binned to at most 300 cells per client, and tables show recent records; the JSON report retains full aggregated curve values.

Findings describe record completeness, initial-to-latest accuracy change when clients match, and controller activity. Missing selection branches or controller transition arrays make their respective counts unavailable, rather than zero. They do **not** infer causality, diagnose harmful collapse, or declare a winning policy from one run. Controller thresholds remain untuned. MPI discovery payload counts, serial estimated payloads, and unmeasured wire traffic are distinguished. The demo's curves and state periods are illustrative, not controller-generated research evidence.

Use **Export report** to download the current scope's configuration, recorded manifest/summary, warnings, findings and aggregated curves as JSON. The report retains the demo flag when applicable.

To generate a small selection-only result:

```sh
run_output=$(mktemp -d /tmp/peershift-view.XXXXXX)
uv run --project backend peershift simulate --config backend/configs/default.toml --output "$run_output"
```

Then import that folder. Learning panels will explain that this run contains no model evaluations. For actual learning curves, import an existing small training run; see [adaptive examples](../docs/ADAPTIVE_EXPLORATION.md). The launcher reuses existing MPI training and does not alter selection, detection, training, aggregation, or transport semantics.

Frontend data tests use Node.js 18+ and its built-in test runner, with no npm dependencies:

```sh
node --test frontend/tests/*.test.cjs
```

If Node is absent, an isolated temporary runtime can be used with `uv run --no-project --with nodejs-wheel node --test frontend/tests/*.test.cjs`. It is a development tool only, not a frontend or backend runtime dependency. Browser QA should additionally cover folder/file imports, invalid input recovery, client filtering, report download and narrow layouts.

## Choose and compare adaptive versions

The policy selector offers **Adaptive V1 · fixed episodes** (`adaptive`) and **Adaptive V2 · variable episodes** (`adaptive_v2`). V1 remains the default and keeps its previous behavior. V2 uses the same warning rule, but fixes each episode's probability within 0.25–0.75 and duration within 2–5 rounds from trigger margins. It does not learn a reward model. The fixed settings panel lists both versions' settings.

Run V1, open its finished saved experiment, and click **Pin current run** below Findings. Run/open V2 with matching settings. The comparison always covers all clients, displays measured outcomes/work, and flags differing or unavailable provenance, partitions and budgets. Manual file imports may include `partitions.json` for matching evidence. The pin stays in browser memory until refresh; selecting another saved run does not mutate it. Incomplete runs and synthetic demos cannot be pinned.

Comparison findings remain descriptive, even when settings match; multiple paired seeds are needed for a policy conclusion. Expanded controller data shows V2 sizing and trigger reasons. Exported reports include the pinned run's summary/config and matching warnings. See [the controller guide](../docs/ADAPTIVE_EXPLORATION.md#adaptive-v2-variable-episode-sizing).

## Additional datasets

The dataset selector now supports `mnist`, `fashion_mnist` (clothing), and `kmnist` (Kuzushiji characters). Each is a separate 28×28 grayscale ten-class task using the same MLP and ToTensor preprocessing. IID and label-skew allocation work for each task; equal numeric labels across different datasets do not have equal meanings. The service requires the selected dataset to be cached and never downloads it automatically.

To populate all three caches explicitly (official HTTPS sources, torchvision resource checksums):

```sh
uv run --project backend --extra learning python -c "from peershift.training import TrainingConfig, load_datasets; [load_datasets(TrainingConfig(dataset=name), download=True) for name in ('mnist','fashion_mnist','kmnist')]"
```

CLI TOML configs use the same dataset keys. Fashion-MNIST and KMNIST use separate standard torchvision cache folders. The [First Round report](../docs/reports/FIRST_ROUND.md) records the initial comparative experiments and their limitations once collected.

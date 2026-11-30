# PeerShift experiment explorer

A local, read-only dashboard for saved PeerShift runs. No build, npm installation, backend API, training launch, or external service is required. Files are read in browser memory, never uploaded or persisted. Refreshing returns to the clearly labelled synthetic demo.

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

Then import that folder. Learning panels will explain that this run contains no model evaluations. For actual learning curves, import an existing small training run; see [adaptive examples](../docs/ADAPTIVE_EXPLORATION.md). The dashboard does not alter selection, detection, training, aggregation, or MPI behavior.

Frontend data tests use Node.js 18+ and its built-in test runner, with no npm dependencies:

```sh
node --test frontend/tests/*.test.cjs
```

If Node is absent, an isolated temporary runtime can be used with `uv run --no-project --with nodejs-wheel node --test frontend/tests/*.test.cjs`. It is a development tool only, not a frontend or backend runtime dependency. Browser QA should additionally cover folder/file imports, invalid input recovery, client filtering, report download and narrow layouts.

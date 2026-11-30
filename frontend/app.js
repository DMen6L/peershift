(function () {
  'use strict';
  const D = globalThis.PeerShiftData;
  const $ = id => document.getElementById(id);
  const escape = value => String(value).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const number = (value, digits = 0) => D.finite(value) ? value.toLocaleString(undefined, { maximumFractionDigits: digits }) : 'Not recorded';
  const percent = value => D.finite(value) ? `${(value * 100).toFixed(1)}%` : 'Not recorded';
  let run = globalThis.PeerShiftDemo.makeDemo();
  let client = null;
  let analysis;
  let pinned = null;

  function comparison() {
    const all = D.analyze(run);
    const final = run.evaluations.filter(r => r.round === run.config.rounds - 1);
    $('pin-comparison').disabled = run.demo || !all.complete || all.lastRound !== run.config.rounds - 1 ||
      final.length !== run.config.num_clients || final.some(r => !D.finite(r.test_accuracy) || !D.finite(r.validation_loss)) ||
      run.summary.aggregation_events !== run.config.num_clients * run.config.rounds;
    if (!pinned) return;
    const result = D.compareRuns(pinned, run);
    const value = (r, a, key) => {
      if (key === 'Accuracy') return percent(a.finalAccuracy);
      if (key === 'Validation loss') return number(D.series(r.evaluations, 'validation_loss').at(-1)?.value, 5);
      if (key === 'Triggers') return number(a.triggers);
      if (key === 'Exploring client-rounds') return number(a.states.exploring);
      if (key === 'Outside-pool selections') return number(a.outside);
      return number(r.summary[key], key === 'runtime_seconds' ? 3 : 0);
    };
    const fields = ['Accuracy', 'Validation loss', 'Triggers', 'Exploring client-rounds', 'Outside-pool selections', 'local_steps', 'selected_model_contributions', 'discovery_sent_model_messages', 'runtime_seconds'];
    $('comparison-results').innerHTML = `<p class="chart-note">Pinned: ${escape(pinned.name)} (${escape(pinned.config.policy)}). Current: ${escape(run.name)} (${escape(run.config.policy)}).</p>` +
      `<p class="chart-note">${result.matched ? 'Settings, provenance, partitions and work budgets match.' : 'Comparison is not verified as matched.'} This is one descriptive comparison, not evidence of reliable policy superiority.</p>` +
      result.warnings.map(w => `<p class="chart-note">${escape(w)}</p>`).join('') +
      table('All-client comparison', ['Metric', `Pinned · ${pinned.config.policy}`, `Current · ${run.config.policy}`], fields.map(key => [key.replaceAll('_', ' '), value(pinned, result.left, key), value(run, result.right, key)]));
  }

  function empty(target, message) { $(target).innerHTML = `<div class="empty">${escape(message)}</div>`; }

  function chart(target, points, label, color, percentAxis = false) {
    if (!points.length) { empty(target, 'No values recorded. Import a training run to see learning curves.'); return; }
    const w = 520, h = 245, left = 54, right = 18, top = 18, bottom = 42;
    const xmin = points[0].round, xmax = Math.max(xmin + 1, points.at(-1).round);
    let ymin = points.reduce((v, p) => Math.min(v, p.value), Infinity);
    let ymax = points.reduce((v, p) => Math.max(v, p.value), -Infinity);
    if (ymin === ymax) { ymin -= 0.05; ymax += 0.05; }
    const pad = (ymax - ymin) * 0.12;
    ymin = Math.max(0, ymin - pad); ymax += pad;
    if (percentAxis) ymax = Math.min(1, ymax);
    const x = r => left + (r - xmin) / (xmax - xmin) * (w - left - right);
    const y = v => top + (ymax - v) / (ymax - ymin) * (h - top - bottom);
    const tick = v => percentAxis ? `${(v * 100).toFixed(0)}%` : v.toFixed(2);
    let svg = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${escape(label)}"><title>${escape(label)}</title>`;
    for (let i = 0; i <= 4; i++) {
      const v = ymin + (ymax - ymin) * i / 4;
      svg += `<line class="grid-line" x1="${left}" x2="${w - right}" y1="${y(v)}" y2="${y(v)}"/><text text-anchor="end" x="${left - 10}" y="${y(v) + 4}">${tick(v)}</text>`;
    }
    const ticks = [...new Set(Array.from({ length: Math.min(6, xmax - xmin + 1) }, (_, i) => Math.round(xmin + i * (xmax - xmin) / Math.min(5, xmax - xmin))))];
    for (const t of ticks) svg += `<text text-anchor="middle" x="${x(t)}" y="${h - bottom + 21}">${t}</text>`;
    // Bound SVG size for long runs; retain endpoints. The table/export keeps full data.
    const stride = Math.max(1, Math.ceil(points.length / 600));
    const sampled = points.filter((_, i) => i % stride === 0 || i === points.length - 1);
    let path = '';
    sampled.forEach((p, i) => {
      const move = i === 0 || p.round - sampled[i - 1].round > stride;
      path += `${move ? 'M' : 'L'}${x(p.round).toFixed(2)},${y(p.value).toFixed(2)} `;
    });
    svg += `<path d="${path}" fill="none" stroke="${color}" stroke-width="2.5" stroke-linejoin="round"/>`;
    for (const p of sampled) svg += `<circle cx="${x(p.round)}" cy="${y(p.value)}" r="${sampled.length > 80 ? 1.5 : 3}" fill="${color}"><title>Round ${p.round}: ${escape(percentAxis ? percent(p.value) : number(p.value, 5))}; ${p.count} client(s)</title></circle>`;
    svg += `<text x="${w / 2}" y="${h - 3}" text-anchor="middle">Round · −1 = initial evaluation</text></svg>`;
    $(target).innerHTML = svg;
  }

  function matrix() {
    const n = run.config.num_clients;
    const max = Math.max(1, ...analysis.matrix.flat());
    const rows = client === null ? Array.from({ length: n }, (_, i) => i) : [client];
    let html = '<table><caption>Receiver ↓ / selected peer → · all recorded rounds</caption><thead><tr><th scope="col">Client</th>';
    for (let j = 0; j < n; j++) html += `<th scope="col">${j}</th>`;
    html += '</tr></thead><tbody>';
    for (const i of rows) {
      html += `<tr><th scope="row">${i}</th>`;
      for (let j = 0; j < n; j++) {
        const value = analysis.matrix[i][j];
        const opacity = value ? 0.12 + 0.86 * value / max : 0.04;
        html += `<td style="background:rgba(8,127,128,${opacity});color:${value / max > 0.6 ? '#fff' : '#30545c'}" title="Client ${i} selected peer ${j}: ${value} times">${i === j ? '—' : value}</td>`;
      }
      html += '</tr>';
    }
    $('matrix-chart').innerHTML = `${html}</tbody></table>`;
  }

  function timeline() {
    if (!analysis.controller.length) { empty('state-chart', 'No controller trace. Baseline policies do not produce adaptive states.'); return; }
    const clients = client === null ? Array.from({ length: run.config.num_clients }, (_, i) => i) : [client];
    const cells = new Map(analysis.controller.map(r => [`${r.client}:${r.round}`, r]));
    // One cell per round for small runs. Long runs are binned, never silently truncated.
    const stride = Math.max(1, Math.ceil(run.config.rounds / 300));
    let html = stride > 1 ? `<p class="chart-note">${stride} rounds per cell; mixed states are labelled in tooltips.</p>` : '';
    for (const id of clients) {
      html += `<div class="timeline-row"><span class="timeline-label">Client ${id}</span><div class="timeline-track">`;
      for (let round = 0; round < run.config.rounds; round += stride) {
        const end = Math.min(run.config.rounds, round + stride), counts = {};
        for (let r = round; r < end; r++) {
          const state = cells.get(`${id}:${r}`)?.state_for_selection ?? 'missing';
          counts[state] = (counts[state] ?? 0) + 1;
        }
        const state = Object.keys(counts).length === 1 ? Object.keys(counts)[0] : 'mixed';
        const title = `Client ${id}, round${stride > 1 ? 's' : ''} ${round}${stride > 1 ? `–${end - 1}` : ''}: ${Object.entries(counts).map(([s, count]) => `${s} (${count})`).join(', ')}`;
        html += `<span class="timeline-cell ${state}" title="${escape(title)}"${state === 'mixed' ? ' style="background:repeating-linear-gradient(135deg,#119889 0 3px,#d8e4ea 3px 6px)"' : ''}></span>`;
      }
      html += '</div></div>';
    }
    html += `<div class="timeline-axis"><span>Round 0</span><span>Round ${run.config.rounds - 1}</span></div>`;
    $('state-chart').innerHTML = html;
  }

  function configList(target, entries) {
    $(target).innerHTML = entries.length ? entries.map(([key, value]) => `<dt>${escape(key.replaceAll('_', ' '))}</dt><dd>${escape(value)}</dd>`).join('') : '<dt>No settings recorded</dt><dd>—</dd>';
  }

  function table(title, headers, rows) {
    return `<h3>${escape(title)}</h3><table class="data-table"><thead><tr>${headers.map(h => `<th scope="col">${escape(h)}</th>`).join('')}</tr></thead><tbody>${rows.map(row => `<tr>${row.map(v => `<td>${escape(v)}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
  }

  function render() {
    analysis = D.analyze(run, client);
    const c = run.config, s = run.summary;
    $('run-name').textContent = run.name;
    $('source-banner').className = `source-banner${run.demo ? ' demo' : ''}`;
    $('source-banner').innerHTML = run.demo ? '<strong>Illustrative demo · synthetic data</strong>Use this to explore the interface. These curves and triggers are not experimental findings.' : run.jobId ? '<strong>Local MPI experiment</strong>Plots show completed rounds from the local training service. Partial runs do not have final summaries.' : '<strong>Local result files loaded</strong>Read-only view. Files are processed in your browser and are not uploaded or changed.';
    const execution = run.demo ? 'Demonstration' : run.exchanges.length || s.discovery_sent_model_messages !== undefined || run.manifest.mpi_library ? 'MPI' : run.evaluations.length ? 'Learning run' : 'Selection run';
    $('run-tags').innerHTML = [c.policy ?? 'policy not recorded', c.dataset ?? 'dataset not recorded', c.partition ?? 'partition not recorded', execution, `Seed ${c.seed ?? 'not recorded'}`].map(t => `<span>${escape(t)}</span>`).join('');
    for (const node of document.querySelectorAll('.scope-note')) node.textContent = client === null ? 'All clients · mean of available values' : `Client ${client}`;
    $('warnings').innerHTML = analysis.warnings.map(w => `<p>${escape(w)}</p>`).join('');
    const collaborators = c.policy === 'closest' ? c.num_collaborators ?? 1 : 1;
    const poolDetail = ['closest', 'random'].includes(c.policy) ? `K is not used by ${c.policy}` : `Top-K pool: ${c.k ?? 'not recorded'}`;
    const stats = [
      ['Configured clients', c.num_clients, client === null ? 'All clients displayed' : `Inspecting client ${client}`],
      ['Planned rounds', c.rounds, `${number(analysis.selected.length)} logged client-rounds in view`],
      ['Collaborators / client / round', collaborators, `${poolDetail} · ${number(analysis.contributions)} contributions in view`],
      ['Latest mean test accuracy', percent(analysis.finalAccuracy), analysis.lastRound === null ? 'No learning evaluations' : `Observed at round ${analysis.lastRound}`]
    ];
    $('stats').innerHTML = stats.map(([label, value, detail]) => `<article class="stat"><div class="stat-label">${escape(label)}</div><div class="stat-value">${escape(value)}</div><div class="stat-detail">${escape(detail)}</div></article>`).join('');
    const accuracy = D.series(analysis.evaluations, 'test_accuracy');
    const loss = D.series(analysis.evaluations, 'validation_loss');
    const diversity = D.series(analysis.selected.map(r => ({ ...r, diversity: r.entropy ?? r.peer_selection_entropy })), 'diversity');
    chart('accuracy-chart', accuracy, 'Held-out test accuracy by round', '#087f80', true);
    chart('loss-chart', loss, 'Post-aggregation local validation loss by round', '#4269b0');
    chart('diversity-chart', diversity, 'Peer-selection entropy by round', '#087f80');
    matrix(); timeline();
    $('verdicts').innerHTML = analysis.verdicts.map(v => `<article class="verdict ${v.tone}"><h3>${escape(v.title)}</h3><p>${escape(run.demo ? 'Illustrative only. ' : '')}${escape(v.text)}</p></article>`).join('');
    const budgets = [
      ['Recorded total local steps', number(s.local_steps)],
      ['Observed model contributions', number(run.selections.reduce((n, r) => n + D.peers(r).length, 0))],
      ['MPI discovery sends', number(s.discovery_sent_model_messages)],
      ['MPI discovery payload sent', D.finite(s.discovery_sent_model_bytes) ? `${number(s.discovery_sent_model_bytes / 1048576, 2)} MiB` : 'Not recorded'],
      ['Serial selected-payload estimate', D.finite(s.estimated_parameter_payload_bytes) ? `${number(s.estimated_parameter_payload_bytes / 1048576, 2)} MiB` : 'Not recorded'],
      ['Selected-payload retransmissions', number(s.selected_payload_retransmission_messages)],
      ['Reported runtime', D.finite(s.runtime_seconds) ? `${number(s.runtime_seconds, 3)} s` : 'Not recorded'],
      ['Extra utility-probe validation passes', number(s.utility_probe_validation_evaluations)],
      ['Learned controller updates', number(s.bandit_updates)],
      ['Mean immediate validation benefit', number(s.mean_aggregation_benefit, 5)]
    ];
    $('budgets').innerHTML = budgets.map(([key, value]) => `<dl class="budget-item"><dt>${escape(key)}</dt><dd>${escape(value)}</dd></dl>`).join('');
    configList('base-config', Object.entries(c).filter(([key]) => !key.startsWith('adaptive_')));
    configList('adaptive-config', Object.entries(c).filter(([key]) => key.startsWith('adaptive_')));
    $('raw-records').textContent = JSON.stringify({ manifest: run.manifest, summary: s }, null, 2);
    const rounds = [...new Set([...accuracy, ...loss, ...diversity].map(r => r.round))].sort((a, b) => a - b);
    const lookup = rows => new Map(rows.map(r => [r.round, r]));
    const a = lookup(accuracy), l = lookup(loss), d = lookup(diversity);
    // Keep the DOM bounded; export includes the full aggregated series.
    $('data-tables').innerHTML = '<p class="chart-note">Latest 200 plotted rounds and 100 selection records. Export the report for all plotted values. Counts show how many clients contributed to the mean.</p>' + table('Plot values', ['Round', 'Test accuracy', 'Accuracy count', 'Validation loss', 'Loss count', 'Entropy'], rounds.slice(-200).map(r => [r, percent(a.get(r)?.value), a.get(r)?.count ?? 0, number(l.get(r)?.value, 5), l.get(r)?.count ?? 0, number(d.get(r)?.value, 5)])) + table('Recent selections', ['Round', 'Client', 'Selected peers', 'Branch'], analysis.selected.slice(-100).map(r => [r.round, r.client, D.peers(r).join(', '), r.selection_branch ?? 'Not recorded']));
    $('data-tables').innerHTML += table('Recent controller decisions', ['Round', 'Client', 'State', 'Outside probability', 'V2 margin', 'Episode rounds', 'Learned reward', 'Reason'], analysis.controller.slice(-100).map(r => [r.round, r.client, r.state_for_selection, number(r.bandit_outside_probability ?? r.effective_exploration_probability, 3), number(r.episode?.trigger_margin_score, 3), r.episode?.planned_rounds ?? (r.controller_version === 3 ? '1 / learned' : 'V1 / unavailable'), number(r.bandit_reward, 4), r.reason ?? 'Not recorded']));
    comparison();
    document.documentElement.dataset.ready = 'true';
  }

  function load(next, preserveClient = false) {
    run = next;
    if (!preserveClient) client = null;
    $('client-select').innerHTML = '<option value="all">All clients · mean</option>' + Array.from({ length: run.config.num_clients }, (_, i) => `<option value="${i}">Client ${i}</option>`).join('');
    $('client-select').value = client === null ? 'all' : String(client);
    $('error').hidden = true;
    render();
  }

  async function importFiles(list) {
    const controls = ['import-button', 'files-button', 'demo-button'];
    controls.forEach(id => $(id).disabled = true);
    $('error').hidden = true;
    try {
      const chosen = new Map();
      let total = 0, name = 'Imported experiment';
      for (const file of list) {
        const path = file.webkitRelativePath || file.name;
        const parts = path.split('/');
        // Never mix rank-local files or multiple result folders into one run.
        if (parts.length > 2 || !D.FILES.includes(file.name)) continue;
        if (chosen.has(file.name)) throw new Error('Select files from one result folder only; duplicate filenames were found.');
        if (parts.length === 2) name = parts[0];
        total += file.size;
        if (file.size > 50 * 1024 * 1024 || total > 100 * 1024 * 1024) throw new Error('Import limit: 50 MiB per log and 100 MiB total. Use a smaller saved run.');
        chosen.set(file.name, file);
      }
      const files = Object.create(null);
      for (const [key, file] of chosen) files[key] = await file.text();
      load(D.parseRun(files, name));
      document.dispatchEvent(new Event('peershift:manual-view'));
    } catch (error) {
      $('error').textContent = `Could not open this run: ${error.message} The previous view is unchanged.`;
      $('error').hidden = false;
    } finally {
      controls.forEach(id => $(id).disabled = false);
      $('folder-input').value = ''; $('files-input').value = '';
    }
  }

  $('import-button').addEventListener('click', () => $('folder-input').click());
  $('files-button').addEventListener('click', () => $('files-input').click());
  for (const id of ['folder-input', 'files-input']) $(id).addEventListener('change', event => { if (event.target.files.length) importFiles(event.target.files); });
  $('client-select').addEventListener('change', event => { client = event.target.value === 'all' ? null : Number(event.target.value); render(); });
  $('pin-comparison').addEventListener('click', () => { pinned = structuredClone(run); comparison(); });
  $('demo-button').addEventListener('click', () => { load(globalThis.PeerShiftDemo.makeDemo()); document.dispatchEvent(new Event('peershift:manual-view')); });
  $('export-button').addEventListener('click', () => {
    const { selected, evaluations, aggregation, controller, matrix, ...findings } = analysis;
    const report = { source: run.name, illustrative_demo: run.demo, scope: client === null ? 'all clients' : `client ${client}`,
      config: run.config, manifest: run.manifest, recorded_summary: run.summary, findings,
      comparison: pinned ? { pinned_source: pinned.name, pinned_config: pinned.config, pinned_summary: pinned.summary,
        warnings: D.compareRuns(pinned, run).warnings, matched: D.compareRuns(pinned, run).matched } : null,
      curves: { test_accuracy: D.series(evaluations, 'test_accuracy'), validation_loss: D.series(evaluations, 'validation_loss'),
        entropy: D.series(selected.map(r => ({ ...r, diversity: r.entropy ?? r.peer_selection_entropy })), 'diversity') },
      limitation: 'Descriptive single-run report. No causal claim or policy-superiority verdict.' };
    const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }));
    const link = document.createElement('a'); link.href = url; link.download = 'peershift-report.json';
    document.body.append(link); link.click(); link.remove(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  load(run);
  document.addEventListener('peershift:job-results', event => {
    const next = D.parseRun(event.detail.files, `MPI experiment ${event.detail.id.slice(0, 8)}`);
    next.jobId = event.detail.id;
    load(next, run.jobId === next.jobId);
  });
})();

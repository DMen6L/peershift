/* Saved-run parsing and descriptive analysis. No training or controller decisions. */
(function (root) {
  'use strict';
  const LOGS = ['selections', 'evaluations', 'controller', 'aggregation', 'exchanges'];
  const FILES = ['config.toml', 'summary.json', 'manifest.json', ...LOGS.map(x => `${x}.jsonl`)];
  const finite = x => typeof x === 'number' && Number.isFinite(x);
  const mean = values => values.length ? values.reduce((a, b) => a + b, 0) / values.length : null;
  const peers = row => row.selected_peers ?? (Number.isInteger(row.selected_peer) ? [row.selected_peer] : []);

  function parseConfig(text) {
    const config = Object.create(null);
    text.replace(/^\uFEFF/, '').split(/\r?\n/).forEach((line, index) => {
      // The backend emits flat scalar TOML. Strip comments only outside quotes.
      let quote = '', escaped = false, end = line.length;
      for (let i = 0; i < line.length; i++) {
        const c = line[i];
        if (escaped) { escaped = false; continue; }
        if (quote === '"' && c === '\\') { escaped = true; continue; }
        if (quote) { if (c === quote) quote = ''; }
        else if (c === '"' || c === "'") quote = c;
        else if (c === '#') { end = i; break; }
      }
      line = line.slice(0, end).trim();
      if (!line) return;
      const match = line.match(/^([A-Za-z_][\w-]*)\s*=\s*(.+)$/);
      if (!match) throw new Error(`config.toml:${index + 1}: expected a flat scalar setting.`);
      const [, key, raw] = match;
      if (Object.hasOwn(config, key)) throw new Error(`config.toml: duplicate setting ${key}.`);
      let value;
      try {
        if (raw.startsWith('"')) { value = JSON.parse(raw); if (typeof value !== 'string') throw Error(); }
        else if (/^'[^']*'$/.test(raw)) value = raw.slice(1, -1);
        else if (raw === 'true' || raw === 'false') value = raw === 'true';
        else if (/^[+-]?(?:\d[\d_]*)(?:\.\d[\d_]*)?(?:[eE][+-]?\d+)?$/.test(raw)) {
          value = Number(raw.replaceAll('_', '')); if (!finite(value)) throw Error();
        } else throw Error();
      } catch { throw new Error(`config.toml:${index + 1}: unsupported value; use the saved backend config.`); }
      config[key] = value;
    });
    for (const key of ['num_clients', 'rounds']) {
      if (!Number.isInteger(config[key]) || config[key] < (key === 'num_clients' ? 2 : 1)) {
        throw new Error(`config.toml: ${key} must be a valid positive integer.`);
      }
    }
    // A display bound keeps accidental huge matrices from freezing the browser.
    if (config.num_clients > 100 || config.rounds > 100000) throw new Error('Dashboard limit: 100 clients and 100,000 rounds.');
    for (const key of ['k', 'num_collaborators', 'adaptive_history_window', 'adaptive_loss_window',
      'adaptive_patience', 'adaptive_exploration_rounds', 'adaptive_cooldown_rounds']) {
      if (config[key] !== undefined && (!Number.isInteger(config[key]) || config[key] < 1)) throw new Error(`config.toml: ${key} must be a positive integer.`);
    }
    if (config.adaptive_warmup_rounds !== undefined && (!Number.isInteger(config.adaptive_warmup_rounds) || config.adaptive_warmup_rounds < 0)) throw new Error('config.toml: invalid adaptive warmup.');
    return config;
  }

  function objectJSON(text, name) {
    let value;
    try { value = JSON.parse(text); } catch { throw new Error(`${name}: invalid JSON.`); }
    if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error(`${name}: expected a JSON object.`);
    return value;
  }

  function parseRun(files, name = 'Imported experiment') {
    if (!Object.hasOwn(files, 'config.toml') || !Object.hasOwn(files, 'selections.jsonl')) {
      throw new Error('Choose one run containing config.toml and selections.jsonl. Optional learning logs will add plots.');
    }
    const config = parseConfig(files['config.toml']);
    const run = { name, config, summary: {}, manifest: {}, demo: false };
    for (const key of ['summary', 'manifest']) {
      if (files[`${key}.json`]) run[key] = objectJSON(files[`${key}.json`], `${key}.json`);
    }
    for (const key of LOGS) {
      const seen = new Set();
      run[key] = [];
      (files[`${key}.jsonl`] ?? '').replace(/^\uFEFF/, '').split(/\r?\n/).forEach((line, index) => {
        if (!line.trim()) return;
        const label = `${key}.jsonl:${index + 1}`;
        const row = objectJSON(line, label);
        const minimum = key === 'evaluations' ? -1 : 0;
        if (!Number.isInteger(row.round) || row.round < minimum || row.round >= config.rounds ||
            !Number.isInteger(row.client) || row.client < 0 || row.client >= config.num_clients) {
          throw new Error(`${label}: round or client is outside the configured range.`);
        }
        const id = `${row.round}:${row.client}`;
        if (seen.has(id)) throw new Error(`${label}: duplicate client-round record.`);
        seen.add(id);
        for (const field of ['test_accuracy', 'test_loss', 'validation_loss', 'entropy', 'peer_selection_entropy',
          'repetition_rate', 'aggregation_benefit', 'effective_exploration_probability']) {
          if (row[field] !== undefined && !finite(row[field])) throw new Error(`${label}: ${field} must be finite.`);
        }
        if (row.test_accuracy !== undefined && (row.test_accuracy < 0 || row.test_accuracy > 1)) {
          throw new Error(`${label}: test_accuracy must be in 0..1.`);
        }
        if (key === 'selections') {
          if (row.selection_branch !== undefined && !['top_k', 'random', 'closest', 'exploration'].includes(row.selection_branch)) {
            throw new Error(`${label}: unknown selection branch.`);
          }
          const selected = peers(row);
          if (!Array.isArray(selected) || !selected.length || new Set(selected).size !== selected.length ||
              selected.some(p => !Number.isInteger(p) || p < 0 || p >= config.num_clients || p === row.client)) {
            throw new Error(`${label}: expected distinct eligible collaborators; self-selection is invalid.`);
          }
          const expected = config.policy === 'closest' ? (config.num_collaborators ?? 1) : 1;
          if (selected.length !== expected) throw new Error(`${label}: collaborator count disagrees with configuration.`);
        }
        if (key === 'controller' && !['normal', 'exploring', 'cooldown'].includes(row.state_for_selection)) {
          throw new Error(`${label}: unknown controller state.`);
        }
        if (key === 'controller' && row.transitions !== undefined && (!Array.isArray(row.transitions) ||
            row.transitions.some(t => !t || !['normal', 'exploring', 'cooldown'].includes(t.to_state)))) {
          throw new Error(`${label}: invalid controller transitions.`);
        }
        run[key].push(row);
      });
      run[key].sort((a, b) => a.round - b.round || a.client - b.client);
    }
    return run;
  }

  function series(rows, field, client = null) {
    const groups = new Map();
    for (const row of rows) {
      if (client !== null && row.client !== client || !finite(row[field])) continue;
      if (!groups.has(row.round)) groups.set(row.round, []);
      groups.get(row.round).push(row[field]);
    }
    return [...groups].sort((a, b) => a[0] - b[0]).map(([round, values]) => ({ round, value: mean(values), count: values.length }));
  }

  function analyze(run, client = null) {
    const { config: c } = run;
    const selected = run.selections.filter(r => client === null || r.client === client);
    const evaluations = run.evaluations.filter(r => client === null || r.client === client);
    const controller = run.controller.filter(r => client === null || r.client === client);
    const aggregation = run.aggregation.filter(r => client === null || r.client === client);
    const width = client === null ? c.num_clients : 1;
    const expected = width * c.rounds;
    const complete = selected.length === expected;
    const lastRound = evaluations.length ? evaluations.reduce((max, r) => Math.max(max, r.round), -1) : null;
    const final = evaluations.filter(r => r.round === lastRound && r.round >= 0);
    const initial = evaluations.filter(r => r.round === -1 && final.some(f => f.client === r.client));
    const initialAccuracy = mean(initial.map(r => r.test_accuracy).filter(finite));
    const finalAccuracy = mean(final.map(r => r.test_accuracy).filter(finite));
    const comparable = initial.length === width && final.length === width &&
      initial.every(r => finite(r.test_accuracy)) && final.every(r => finite(r.test_accuracy));
    const matrix = Array.from({ length: c.num_clients }, () => Array(c.num_clients).fill(0));
    for (const row of selected) for (const peer of peers(row)) matrix[row.client][peer]++;
    const states = { normal: 0, exploring: 0, cooldown: 0 };
    for (const row of controller) states[row.state_for_selection]++;
    const transitionsKnown = controller.length > 0 && controller.every(row => Array.isArray(row.transitions));
    const branchesKnown = selected.length > 0 && selected.every(row => typeof row.selection_branch === 'string');
    const triggers = transitionsKnown ? controller.reduce((sum, row) => sum + row.transitions.filter(t => t.to_state === 'exploring').length, 0) : null;
    const outside = branchesKnown ? selected.filter(r => r.selection_branch === 'exploration').length : null;
    const warnings = [];
    if (!complete) warnings.push(`Selection log contains ${selected.length} of ${expected} expected client-rounds. This is an incomplete run.`);
    if (evaluations.length && (final.length !== width || lastRound !== c.rounds - 1)) warnings.push('Final evaluations are incomplete. Learning numbers describe only the available records.');
    if (c.policy === 'adaptive' && controller.length !== selected.length) warnings.push('Controller trace is missing or incomplete; adaptive activity cannot be fully audited.');
    if (selected.length && !branchesKnown) warnings.push('Selection branches are missing from some records. The actual outside-pool choice count is unavailable.');
    if (controller.length && !transitionsKnown) warnings.push('Controller transitions are missing from some records. The exploration trigger count is unavailable.');
    if (c.policy === 'adaptive' && (c.k ?? 2) >= c.num_clients - 1) warnings.push('No peers exist outside Top-K. Adaptive exploration cannot change the candidate pool.');
    if (c.policy === 'adaptive') {
      const earliest = Math.max(c.adaptive_history_window ?? 10, c.adaptive_loss_window ?? 6, c.adaptive_warmup_rounds ?? 10) + (c.adaptive_patience ?? 3) - 1;
      if (c.rounds <= earliest) warnings.push(`This configuration ends before the earliest possible adaptive trigger (round ${earliest}, counted from zero).`);
    }
    const verdicts = [{ title: complete ? 'Selection records complete' : 'Partial experiment', tone: complete ? 'good' : 'warn',
      text: `${selected.length.toLocaleString()} / ${expected.toLocaleString()} expected client-round selections. Import a finished output folder for a complete view.` }];
    if (comparable && lastRound >= 0) {
      const change = (finalAccuracy - initialAccuracy) * 100;
      verdicts.push({ title: `Test accuracy ${change >= 0 ? 'rose' : 'fell'} ${Math.abs(change).toFixed(1)} percentage points`, tone: 'neutral',
        text: `Initial to latest observed round ${lastRound}, across ${width} client${width === 1 ? '' : 's'}. This describes training progress; it does not isolate the effect of exploration.` });
    } else verdicts.push({ title: 'Learning conclusion unavailable', tone: 'neutral', text: 'Matched initial and latest test evaluations for every displayed client are needed. Selection-only runs contain no learning evidence.' });
    if (controller.length) verdicts.push({ title: triggers === null ? 'Exploration trigger count unavailable' : `${triggers} exploration trigger${triggers === 1 ? '' : 's'}`, tone: 'neutral',
      text: `${states.exploring} recorded client-rounds in Exploring; ${outside === null ? 'actual outside-pool choice count unavailable' : `${outside} actual outside-pool choices in the selection records`}. A trigger indicates the configured warning rule fired, not proven harmful collapse.` });
    verdicts.push({ title: 'Policy advantage remains untested', tone: 'neutral', text: 'A single run cannot establish that adaptive exploration beats a baseline. That needs matched configurations and multiple paired seeds.' });
    return { selected, evaluations, controller, aggregation, matrix, expected, complete, finalAccuracy,
      initialAccuracy, lastRound, triggers, outside, states, warnings, verdicts,
      contributions: selected.reduce((n, row) => n + peers(row).length, 0),
      meanBenefit: mean(aggregation.map(r => r.aggregation_benefit).filter(finite)) };
  }

  const api = { FILES, parseConfig, parseRun, series, analyze, peers, mean, finite };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  root.PeerShiftData = api;
})(globalThis);

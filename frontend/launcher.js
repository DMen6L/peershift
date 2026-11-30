(function () {
  'use strict';
  const $ = id => document.getElementById(id);
  const form = $('launch-form');
  const field = name => form.elements.namedItem(name);
  const active = status => ['pending', 'running'].includes(status);
  let token = null, selected = null, connected = false, viewingJob = false, busy = false;
  let jobs = [], timer, refreshVersion = 0;

  function controls(clearErrors = false) {
    const n = Number(field('num_clients').value), policy = field('policy').value;
    field('k').max = field('num_collaborators').max = String(n - 1);
    field('k').disabled = ['random', 'closest'].includes(policy);
    field('num_collaborators').disabled = policy !== 'closest';
    field('labels_per_client').disabled = field('partition').value !== 'label_skew';
    if (policy !== 'closest') field('num_collaborators').value = '1';
    if (clearErrors) for (const input of form.querySelectorAll('input')) input.setCustomValidity('');
    const notes = ['Each client is an independent MPI rank. K is a candidate pool, not the number of collaborators.'];
    if (globalThis.PeerShiftData.adaptivePolicy(policy) && Number(field('k').value) >= n - 1) notes.push('No peers exist outside Top-K; exploration will stay disabled.');
    if (globalThis.PeerShiftData.adaptivePolicy(policy) && Number(field('rounds').value) < (policy === 'adaptive_bandit' ? 11 : 13)) notes.push(policy === 'adaptive_bandit' ? 'Learned decisions need ten completed observations with the default settings.' : 'Default adaptive settings cannot trigger before round 12 (zero-based).');
    if (field('partition').value === 'label_skew' && Number(field('labels_per_client').value) * n < 10) notes.push('This allocation cannot cover all ten digit classes globally.');
    $('form-explanation').textContent = notes.join(' ');
    $('launch-fields').disabled = !connected || busy || jobs.some(j => active(j.status));
  }

  async function api(path, settings) {
    const response = await fetch(path, { cache: 'no-store', ...(settings === undefined ? {} : {
      method: 'POST', headers: { 'Content-Type': 'application/json', 'X-PeerShift-Token': token }, body: JSON.stringify(settings)
    }) });
    let data;
    try { data = await response.json(); } catch { throw new Error('Local experiment service is unavailable. Start it with peershift dashboard.'); }
    if (!response.ok) {
      for (const [name, message] of Object.entries(data.fields ?? {})) field(name)?.setCustomValidity(message);
      form.reportValidity();
      throw new Error(data.error ?? 'Request failed');
    }
    return data;
  }

  function error(message) { $('launch-error').textContent = message; $('launch-error').hidden = false; }

  async function refresh() {
    const version = ++refreshVersion;
    clearTimeout(timer);
    try {
      const list = await api('/api/runs');
      if (version !== refreshVersion) return;
      jobs = list.jobs;
      const dropdown = $('job-select');
      dropdown.replaceChildren(new Option('Select an experiment', ''));
      for (const job of jobs) dropdown.add(new Option(`${job.id.slice(0, 8)} · ${job.config.policy} · ${job.config.num_clients} clients · ${job.status}`, job.id));
      if (!selected && viewingJob) selected = jobs.find(j => active(j.status))?.id ?? jobs[0]?.id ?? null;
      dropdown.value = selected ?? '';
      if (selected) {
        const job = await api(`/api/runs/${selected}`);
        // Ignore responses from a job switched away from while the request was in flight.
        if (job.id !== selected || version !== refreshVersion) return;
        $('job-status').textContent = `${job.status} · ${job.completed_rounds}/${job.config.rounds} completed rounds${job.error ? ` · ${job.error}` : ''}${job.artifact_error ? ` · ${job.artifact_error}` : ''}`;
        $('job-progress').max = job.config.rounds;
        $('job-progress').value = job.completed_rounds;
        $('process-output').textContent = job.output || 'No process output yet.';
        $('cancel-button').disabled = !active(job.status);
        if (viewingJob && job.files['config.toml']) document.dispatchEvent(new CustomEvent('peershift:job-results', { detail: job }));
      } else {
        $('job-status').textContent = 'No experiment selected.';
        $('cancel-button').disabled = true;
        $('job-progress').value = 0;
        $('process-output').textContent = 'No output yet.';
      }
      controls();
    } catch (e) { error(e.message); }
    finally { if (connected && version === refreshVersion) timer = setTimeout(refresh, 1000); }
  }

  form.addEventListener('input', () => controls(true));
  form.addEventListener('change', () => controls(true));
  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (!form.reportValidity() || busy) return;
    $('launch-error').hidden = true;
    const settings = {};
    for (const name of ['seed', 'num_clients', 'rounds', 'policy', 'k', 'partition', 'labels_per_client', 'num_collaborators', 'dataset']) {
      const input = field(name);
      if (!input.disabled) settings[name] = input.type === 'number' ? Number(input.value) : input.value;
    }
    busy = true; controls();
    try {
      const job = await api('/api/runs', settings);
      selected = job.id; viewingJob = true;
      await refresh();
    } catch (e) { error(e.message); }
    finally { busy = false; controls(); }
  });
  $('job-select').addEventListener('change', () => { selected = $('job-select').value || null; viewingJob = Boolean(selected); refresh(); });
  $('cancel-button').addEventListener('click', async () => {
    $('cancel-button').disabled = true;
    try { await api(`/api/runs/${selected}/cancel`, {}); await refresh(); }
    catch (e) { error(e.message); }
  });
  document.addEventListener('peershift:manual-view', () => { viewingJob = false; });

  async function connect() {
    try {
      const session = await api('/api/session'); token = session.token; connected = true;
      $('service-status').textContent = session.prerequisites.length ? session.prerequisites.join(' ') : 'Local MPI service ready. One experiment at a time; runs are saved on this computer.';
      viewingJob = true;
      await refresh();
    } catch {
      $('service-status').textContent = 'Viewing files only. To launch MPI training, start: uv run --project backend --extra learning --extra mpi peershift dashboard';
    }
    controls();
  }
  connect();
})();

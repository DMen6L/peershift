"""Read committed round prefixes without exposing partially flushed MPI logs."""
import json
from .adaptive_v2 import ADAPTIVE_POLICIES

LOGS = ('selections', 'evaluations', 'aggregation', 'controller', 'exchanges')


def snapshot(directory, config, *, final=False):
    files = {'config.toml': (directory.parent/'config.toml').read_text(), 'selections.jsonl': ''}
    rows = {}
    for name in LOGS:
        path = directory/f'{name}.jsonl'
        records = []
        if path.exists():
            if path.stat().st_size > 50*1024*1024:
                raise ValueError(f'{path.name} exceeds dashboard read limit')
            text = path.read_text()
            lines = text.splitlines(keepends=True)
            for line in lines:
                if not line.endswith('\n'):
                    if final:
                        raise ValueError(f'Unfinished final record in {path.name}')
                    break
                if line.strip():
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError(f'Invalid record in {path.name}')
                    records.append(row)
        rows[name] = records
    required = ['selections', 'evaluations', 'aggregation']
    if config['policy'] in ADAPTIVE_POLICIES:
        required.append('controller')
    n = config['num_clients']
    # A duplicate cannot stand in for a missing client's record.
    coverage = {}
    for name in required:
        coverage[name] = {}
        for row in rows[name]:
            r, c = row.get('round'), row.get('client')
            if type(r) is not int or type(c) is not int or not -1 <= r < config['rounds'] or not 0 <= c < n:
                raise ValueError(f'Invalid client/round in {name}.jsonl')
            clients = coverage[name].setdefault(r, set())
            if c in clients:
                raise ValueError(f'Duplicate client-round in {name}.jsonl')
            clients.add(c)
    completed = 0
    while completed < config['rounds'] and all(len(coverage[name].get(completed, ())) == n for name in required):
        completed += 1
    initial_ready = len(coverage['evaluations'].get(-1, ())) == n
    for name, records in rows.items():
        selected = [r for r in records if (r['round'] == -1 and name == 'evaluations' and initial_ready)
                    or 0 <= r['round'] < completed]
        if selected or name == 'selections':
            files[f'{name}.jsonl'] = ''.join(json.dumps(r)+'\n' for r in selected)
    manifest = directory/'manifest.json'
    if manifest.exists():
        try:
            files['manifest.json'] = json.dumps(json.loads(manifest.read_text()))
        except json.JSONDecodeError:
            if final:
                raise
    partitions = directory/'partitions.json'
    if partitions.exists():
        try:
            files['partitions.json'] = json.dumps(json.loads(partitions.read_text()))
        except json.JSONDecodeError:
            if final:
                raise
    if final:
        if completed != config['rounds'] or not initial_ready:
            raise ValueError('Training exited without complete round/evaluation artifacts')
        if not manifest.is_file() or any(not (directory/f'rank-{rank}'/'final_model.pt').is_file() for rank in range(n)):
            raise ValueError('Training exited without its manifest and all rank checkpoints')
        summary = json.loads((directory/'summary.json').read_text())
        expected = n*config['rounds']
        if (summary.get('aggregation_events') != expected or
                summary.get('selected_model_contributions') != expected*config['num_collaborators'] or
                summary.get('local_steps') != expected*config['local_steps'] or
                summary.get('discovery_sent_model_messages') != expected*(n-1) or
                summary.get('selected_payload_retransmission_messages') != 0):
            raise ValueError('Final summary disagrees with the configured training budget')
        files['summary.json'] = json.dumps(summary)
    return {'files': files, 'completed_rounds': completed}

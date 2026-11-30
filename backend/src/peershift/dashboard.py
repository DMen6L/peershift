"""Loopback-only dashboard and bounded, single-job MPI supervisor (POSIX)."""
from dataclasses import asdict
import fcntl
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit
import uuid

from .dashboard_results import snapshot
from .datasets import DATASETS, cached

REPO = Path(__file__).resolve().parents[3]
ACTIVE = ('pending', 'running')
FIELDS = {'seed', 'num_clients', 'rounds', 'policy', 'k', 'partition', 'labels_per_client', 'num_collaborators', 'dataset'}
DEFAULTS = dict(seed=42, num_clients=3, rounds=30, policy='adaptive', k=1,
                partition='iid', labels_per_client=4, num_collaborators=1, dataset='mnist')


class RequestError(ValueError):
    def __init__(self, message, status=400, fields=None):
        super().__init__(message)
        self.status, self.fields = status, fields or {}


def configuration(settings):
    if not isinstance(settings, dict) or set(settings)-FIELDS:
        raise RequestError('Only the displayed experiment settings are accepted')
    data = DEFAULTS | settings
    errors = {}
    for key, low, high in (('seed', 0, 2**31-1), ('num_clients', 2, 6), ('rounds', 1, 100),
                           ('k', 1, 5), ('labels_per_client', 1, 10), ('num_collaborators', 1, 5)):
        if type(data[key]) is not int or not low <= data[key] <= high:
            errors[key] = f'Must be an integer from {low} to {high}'
    if data['policy'] not in ('top_k', 'random', 'fixed_exploration', 'closest', 'adaptive', 'adaptive_v2', 'adaptive_bandit'):
        errors['policy'] = 'Choose an existing policy'
    if data['partition'] not in ('iid', 'label_skew'):
        errors['partition'] = 'Choose IID or label-skew'
    if not isinstance(data['dataset'], str) or data['dataset'] not in DATASETS:
        errors['dataset'] = 'Choose MNIST, Fashion-MNIST, or Kuzushiji-MNIST'
    if not errors:
        if data['policy'] not in ('closest', 'random') and data['k'] >= data['num_clients']:
            errors['k'] = 'K must be less than the number of clients'
        if data['num_collaborators'] >= data['num_clients']:
            errors['num_collaborators'] = 'Collaborators must be less than the number of clients'
        if data['policy'] != 'closest' and data['num_collaborators'] != 1:
            errors['num_collaborators'] = 'Only closest supports more than one collaborator'
    if errors:
        raise RequestError('Check the highlighted settings', fields=errors)
    try:
        from .training import TrainingConfig
    except ImportError as error:
        raise RequestError('Install prerequisites: uv sync --project backend --extra learning --extra mpi', 503) from error
    # Inactive controls cannot affect the resolved small profile.
    if data['policy'] in ('random', 'closest'):
        data['k'] = 1
    if data['partition'] == 'iid':
        data['labels_per_client'] = 4
    return asdict(TrainingConfig(**data, local_steps=2, batch_size=16, hidden_size=16,
        train_per_client=64, validation_per_client=16, test_samples=64,
        similarity_metric='sum_tensor_l2', aggregation_rule='uniform_self_and_peers',
        data_dir=str(REPO/'backend/data')))


class JobManager:
    def __init__(self, root, *, timeout=900, grace=5):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.store_lock = (self.root/'.dashboard.lock').open('a')
        try:
            fcntl.flock(self.store_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.store_lock.close()
            raise RuntimeError('Another dashboard is using this output directory') from None
        self.lock = threading.RLock()
        self.timeout, self.grace = timeout, grace
        self.jobs, self.processes, self.threads = {}, {}, []
        self.stops = {}
        self.closed = False
        for path in self.root.glob('*/job.json'):
            if not re.fullmatch(r'[0-9a-f]{32}', path.parent.name):
                continue
            try:
                job = json.loads(path.read_text())
                if job['id'] != path.parent.name or not isinstance(job['config'], dict):
                    continue
                if job['status'] in ACTIVE:
                    job.update(status='interrupted', error='Dashboard restarted; previous process IDs were not adopted')
                self.jobs[job['id']] = job
                self._save(job)
            except (OSError, ValueError, KeyError, TypeError):
                continue

    def _save(self, job):
        path = self.root/job['id']/'job.json'
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(job))
        temp.replace(path)

    def prerequisites(self, dataset='mnist'):
        errors = []
        if not shutil.which('mpiexec'):
            errors.append('Install an MPI runtime with mpiexec on PATH.')
        if any(find_spec(name) is None for name in ('torch', 'torchvision', 'mpi4py', 'numpy')):
            errors.append('Run uv sync --project backend --extra learning --extra mpi and start this server in that environment.')
        if not cached(dataset, REPO/'backend/data'):
            errors.append(f'{DATASETS.get(dataset, dataset)} is not cached in backend/data. Download it using the frontend README setup command, then retry.')
        return errors

    def list(self):
        with self.lock:
            return [dict(job) for job in sorted(self.jobs.values(), key=lambda j: j['created'], reverse=True)]

    def create(self, settings):
        config = configuration(settings)
        errors = self.prerequisites(config['dataset'])
        if errors:
            raise RequestError(' '.join(errors), 503)
        with self.lock:
            if self.closed:
                raise RequestError('Dashboard is shutting down', 503)
            if any(job['status'] in ACTIVE for job in self.jobs.values()) or any(t.is_alive() for t in self.threads):
                raise RequestError('An experiment is already running; wait or cancel it first', 409)
            identifier = uuid.uuid4().hex
            folder = self.root/identifier
            folder.mkdir()
            (folder/'config.toml').write_text(''.join(f'{k} = {json.dumps(v)}\n' for k, v in config.items()))
            job = dict(id=identifier, status='pending', created=time.time(), config=config, error=None)
            self.jobs[identifier] = job
            self.stops[identifier] = threading.Event()
            self._save(job)
            thread = threading.Thread(target=self._run, args=(identifier,), daemon=True)
            self.threads.append(thread)
            thread.start()
            return dict(job)

    def command(self, job):
        folder = self.root/job['id']
        return [shutil.which('mpiexec'), '-n', str(job['config']['num_clients']), sys.executable,
                '-m', 'peershift', 'mpi-train', '--config', str(folder/'config.toml'),
                '--output', str(folder/'results')]

    @staticmethod
    def _signal(process, sig):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass

    def _terminate(self, process):
        self._signal(process, signal.SIGTERM)
        # Kill the group even if the launcher exits before a descendant rank.
        deadline = time.monotonic()+self.grace
        while time.monotonic() < deadline:
            process.poll()
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                break
            time.sleep(.05)
        self._signal(process, signal.SIGKILL)
        process.wait()

    def _run(self, identifier):
        process = None
        group_stopped = False
        job = self.jobs[identifier]
        stop = self.stops[identifier]
        try:
            with (self.root/identifier/'process.log').open('wb') as log:
                with self.lock:
                    if stop.is_set():
                        job.update(status='cancelled')
                        return
                    process = subprocess.Popen(self.command(job), cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL, start_new_session=True,
                        env=os.environ | {'PYTHONUNBUFFERED': '1'})
                    self.processes[identifier] = process
                    job.update(status='running', started=time.time())
                    self._save(job)
                start = time.monotonic()
                while process.poll() is None:
                    if stop.wait(.1):
                        self._terminate(process)
                        group_stopped = True
                        break
                    if time.monotonic()-start >= self.timeout:
                        self._terminate(process)
                        group_stopped = True
                        with self.lock:
                            job.update(status='failed', error='Experiment exceeded the 15-minute dashboard timeout')
                        break
                with self.lock:
                    if stop.is_set():
                        job.update(status='interrupted' if self.closed else 'cancelled')
                    elif job['status'] == 'failed':
                        pass
                    elif process.returncode != 0:
                        job.update(status='failed', error=f'MPI training exited with code {process.returncode}; see process output')
                    else:
                        snapshot(self.root/identifier/'results', job['config'], final=True)
                        job.update(status='completed')
        except Exception as error:
            with self.lock:
                job.update(status='failed', error=str(error))
        finally:
            if process is not None and not group_stopped:
                try:
                    self._terminate(process)
                except Exception as error:
                    with self.lock:
                        job.update(status='failed', error=f'Process cleanup failed: {error}')
            with self.lock:
                self.processes.pop(identifier, None)
                job['finished'] = time.time()
                self._save(job)

    def get(self, identifier):
        with self.lock:
            if identifier not in self.jobs:
                raise RequestError('Experiment not found', 404)
            job = dict(self.jobs[identifier])
        folder = self.root/identifier
        try:
            result = snapshot(folder/'results', job['config'], final=job['status'] == 'completed')
        except (OSError, ValueError, KeyError, TypeError) as error:
            result = {'files': {}, 'completed_rounds': 0, 'artifact_error': str(error)}
        log = folder/'process.log'
        output = ''
        if log.exists():
            with log.open('rb') as stream:
                stream.seek(max(0, log.stat().st_size-16384))
                output = stream.read(16384).decode('utf-8', errors='replace')
        return job | result | {'output': output}

    def cancel(self, identifier):
        with self.lock:
            if identifier not in self.jobs:
                raise RequestError('Experiment not found', 404)
            if self.jobs[identifier]['status'] in ACTIVE:
                self.stops[identifier].set()
            return dict(self.jobs[identifier])

    def close(self):
        with self.lock:
            self.closed = True
            for stop in self.stops.values():
                stop.set()
        for thread in self.threads:
            thread.join()
        fcntl.flock(self.store_lock, fcntl.LOCK_UN)
        self.store_lock.close()


class DashboardHandler(SimpleHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(5)

    def _json(self, value, status=200):
        data = json.dumps(value).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(data)

    def _trusted(self, mutation=False):
        port = self.server.server_port
        hosts = {f'127.0.0.1:{port}', f'localhost:{port}'}
        if self.headers.get('Host') not in hosts:
            raise RequestError('Use the local dashboard address', 403)
        origin = self.headers.get('Origin')
        if origin is not None and origin not in {f'http://{host}' for host in hosts}:
            raise RequestError('Cross-origin requests are not accepted', 403)
        if mutation and not secrets.compare_digest(self.headers.get('X-PeerShift-Token', '').encode(), self.server.token.encode()):
            raise RequestError('Refresh the dashboard session before submitting', 403)

    def do_GET(self):
        try:
            self._trusted()
            path = urlsplit(self.path).path
            if path == '/api/session':
                self._json(dict(token=self.server.token, defaults=DEFAULTS, prerequisites=self.server.manager.prerequisites(),
                    dataset_cache={name: cached(name, REPO/'backend/data') for name in DATASETS}))
            elif path == '/api/runs':
                self._json({'jobs': self.server.manager.list()})
            elif re.fullmatch(r'/api/runs/[0-9a-f]{32}', path):
                self._json(self.server.manager.get(path.rsplit('/', 1)[-1]))
            elif path.startswith('/api/'):
                raise RequestError('Endpoint not found', 404)
            elif path in ('/', '/index.html', '/styles.css', '/data.js', '/demo.js', '/app.js', '/launcher.js'):
                super().do_GET()
            else:
                raise RequestError('Asset not found', 404)
        except RequestError as error:
            self._json({'error': str(error), 'fields': error.fields}, error.status)
        except (OSError, ValueError, RuntimeError) as error:
            self._json({'error': str(error)}, 500)

    def do_POST(self):
        try:
            self._trusted(mutation=True)
            if self.headers.get_content_type() != 'application/json' or self.headers.get('Transfer-Encoding'):
                raise RequestError('Use a JSON request body')
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 4096:
                    raise ValueError()
                settings = json.loads(self.rfile.read(length))
            except (ValueError, UnicodeError):
                raise RequestError('Expected a JSON body of at most 4096 bytes') from None
            path = urlsplit(self.path).path
            if path == '/api/runs':
                self._json(self.server.manager.create(settings), 202)
            elif re.fullmatch(r'/api/runs/[0-9a-f]{32}/cancel', path):
                self._json(self.server.manager.cancel(path.split('/')[3]), 202)
            else:
                raise RequestError('Endpoint not found', 404)
        except RequestError as error:
            self._json({'error': str(error), 'fields': error.fields}, error.status)
        except (OSError, ValueError, RuntimeError) as error:
            self._json({'error': str(error)}, 500)

    def do_HEAD(self):
        # No generic directory traversal/serving through the inherited HEAD handler.
        self.send_error(405)


def make_server(manager, port=8000):
    frontend = REPO/'frontend'
    if not (frontend/'index.html').is_file():
        raise RuntimeError('Dashboard assets require the PeerShift source checkout')
    server = ThreadingHTTPServer(('127.0.0.1', port), partial(DashboardHandler, directory=str(frontend)))
    server.manager = manager
    server.token = secrets.token_urlsafe(32)
    return server


def serve(port=8000, output_root=None):
    manager = JobManager(output_root or REPO/'backend/runs/dashboard')
    server = None
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    previous_term = signal.signal(signal.SIGTERM, interrupted)
    try:
        server = make_server(manager, port)
        print(f'PeerShift dashboard: http://127.0.0.1:{server.server_port}', flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if server:
            server.server_close()
        manager.close()
        signal.signal(signal.SIGTERM, previous_term)

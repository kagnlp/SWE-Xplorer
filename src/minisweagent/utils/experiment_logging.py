"""Durable experiment telemetry, without changing inference or search decisions."""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
import gzip
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import random
import logging
import subprocess
import threading
import time
from urllib.parse import urlsplit, urlunsplit
import uuid
import zipfile


_context = ContextVar("experiment_call_context", default={})
_active_call = ContextVar("experiment_active_call", default=None)
_state_lock = threading.RLock()
SCHEMA_VERSION = 1
SECRET_KEYS = {"api_key", "api-key", "apikey", "x-api-key", "authorization", "password", "secret",
               "access_token", "token", "hf_token", "aws_access_key_id", "aws_secret_access_key"}


def clean(value):
    """JSON-safe configuration/metadata with explicit secret fields redacted."""
    if isinstance(value, dict):
        return {str(k): "[REDACTED]" if str(k).lower() in SECRET_KEYS
                or str(k).lower().endswith(('_api_key', '_access_token', '_password', '_secret')) else clean(v)
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return str(value)


def clean_config(value):
    data = clean(value)
    if isinstance(data, dict):
        for k, v in data.items():
            if k in {"api_base", "base_url", "api_url"} and isinstance(v, str):
                parts = urlsplit(v)
                host = parts.netloc.rsplit("@", 1)[-1]
                data[k] = urlunsplit((parts.scheme, host, parts.path, "", ""))
            else:
                data[k] = clean_config(v)
    elif isinstance(data, list):
        data = [clean_config(v) for v in data]
    elif isinstance(data, str) and data.startswith(('http://', 'https://')):
        parts = urlsplit(data)
        data = urlunsplit((parts.scheme, parts.netloc.rsplit('@', 1)[-1], parts.path, '', ''))
    return data


def call_context():
    return dict(_context.get())


@contextmanager
def inference_context(**fields):
    token = _context.set(_context.get() | fields)
    try:
        yield
    finally:
        _context.reset(token)


def numeric(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def normalize_usage(usage):
    """Unknown provider metrics stay None; absence is never a zero cache hit."""
    if hasattr(usage, "model_dump"):
        usage = usage.model_dump()
    usage = usage if isinstance(usage, dict) else {}
    prompt = numeric(usage.get("prompt_tokens", usage.get("input_tokens")))
    output = numeric(usage.get("completion_tokens", usage.get("output_tokens")))
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    if hasattr(details, "model_dump"):
        details = details.model_dump()
    details = details if isinstance(details, dict) else {}
    cached = numeric(details.get("cached_tokens"))
    if cached is None:
        cached = numeric(usage.get("cache_read_input_tokens", usage.get("cached_tokens")))
    written = numeric(details.get("cache_write_tokens", usage.get("cache_creation_input_tokens")))
    return {"input_tokens": prompt, "output_tokens": output,
            "cache_read_input_tokens": cached, "cache_creation_input_tokens": written,
            "uncached_input_tokens": max(0, prompt - cached) if prompt is not None and cached is not None else None,
            "provider_usage": clean(usage)}


class UsageMetrics:
    def __init__(self):
        self.lock = threading.RLock()
        self.counts = Counter()
        self.phases = {}

    def add(self, record):
        with self.lock:
            self._add(self.counts, record)
            self._add(self.phases.setdefault(record["phase"], Counter()), record)

    @staticmethod
    def _add(c, r):
        c['completed_query_records'] += 1
        c['failed_queries'] += r['status'] != 'success'
        c['http_attempts'] += r['attempts']
        c['elapsed_seconds'] += r['elapsed_seconds']
        c['request_seconds'] += r['request_seconds']
        for field in ['input_tokens', 'output_tokens', 'cache_read_input_tokens', 'cache_creation_input_tokens']:
            if r[field] is not None:
                c[field] += r[field]
                c[field + '_reported_queries'] += 1
        if r['cache_read_input_tokens'] is not None and r['input_tokens'] is not None:
            c['input_tokens_with_cache_reporting'] += r['input_tokens']

    @staticmethod
    def _dump(c):
        result = dict(c)
        for f in ['input_tokens', 'output_tokens', 'cache_read_input_tokens', 'cache_creation_input_tokens']:
            result.setdefault(f + '_reported_queries', 0)
            if not c[f + '_reported_queries']:
                result[f] = None
        denominator = c['input_tokens_with_cache_reporting']
        result['cache_hit_rate_on_reported_input'] = c['cache_read_input_tokens'] / denominator if denominator else None
        result['cache_reporting_complete'] = (
            c['completed_query_records'] > 0 and c['cache_read_input_tokens_reported_queries'] == c['completed_query_records']
        )
        return result

    def snapshot(self):
        with self.lock:
            return self._dump(self.counts) | {"by_phase": {k: self._dump(v) for k, v in self.phases.items()}}


def model_metrics(model):
    with _state_lock:
        metrics = model.__dict__.get('_experiment_usage')
        if metrics is None:
            metrics = UsageMetrics()
            model._experiment_usage = metrics
        return metrics


def model_stats(model):
    metrics = model.__dict__.get('_experiment_usage')
    return {"instance_cost": getattr(model, 'cost', 0.0), "api_calls": getattr(model, 'n_calls', 0),
            "input_tokens": getattr(model, 'input_tokens', 0), "output_tokens": getattr(model, 'output_tokens', 0),
            "telemetry": metrics.snapshot() if metrics else None}


class ExperimentRecorder:
    """One compressed, append-only stream per task attempt, safe across threads."""
    def __init__(self, directory, *, run_id=None, save_prompts=True):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.attempt_id = uuid.uuid4().hex
        self.run_id = run_id
        self.path = self.directory / f"telemetry.{self.attempt_id}.jsonl.gz"
        self.save_prompts = save_prompts
        self.lock = threading.RLock()
        self.sequence = 0
        self.started = time.perf_counter()
        self.failed_records = 0

    def record(self, event, **fields):
        """Append one event. A logging failure is warned about, never raised into the run."""
        try:
            self._record(event, fields)
        except Exception as exc:
            with self.lock:
                self.failed_records += 1
                first = self.failed_records == 1
            if first:
                logging.getLogger(__name__).warning(
                    "Could not write telemetry event '%s' to %s: %r. The run continues; "
                    "further failures are only counted.", event, self.path, exc)

    def _record(self, event, fields):
        with self.lock:
            self.sequence += 1
            record = {"schema_version": SCHEMA_VERSION, "run_id": self.run_id,
                      "attempt_id": self.attempt_id, "sequence": self.sequence,
                      "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                      "since_task_start_seconds": time.perf_counter() - self.started,
                      "event": event, **fields}
            with gzip.open(self.path, 'at', encoding='utf-8', errors='backslashreplace') as f:
                f.write(json.dumps(clean(record), ensure_ascii=False, allow_nan=False) + '\n')


def node_snapshot(node):
    action = getattr(node, 'last_action', None) or {}
    return {"node_id": node.id, "parent_id": node.parent.id if node.parent else None,
            **{k: getattr(node, k, None) for k in ['state_hash', 'commit', 'level', 'order', 'itr',
                'raw_value', 'value', 'merged_value', 'executed', 'visible', 'merged', 'cache_hit',
                'modifies_code', 'modified_files', 'is_terminating', 'is_submission', 'system_generated']},
            "action_type": action.get('type'), "command": action.get('command')}


def agent_event(agent, event, **fields):
    recorder = agent.__dict__.get('experiment_recorder')
    if recorder is None:
        return
    resources = {}
    for name, model in [('coding', getattr(agent, 'model', None)),
                        ('reward', getattr(getattr(agent, 'reward_model', None), 'model', None))]:
        if model is not None:
            resources[name] = model_stats(model)
    recorder.record(event, expansion=getattr(agent, 'n_expanded', 0),
                    iteration=getattr(agent, 'itr', None), resources=resources, **fields)


def log_model_attempt(function):
    @wraps(function)
    def wrapped(self, *args, **kwargs):
        active = _active_call.get()
        start = time.perf_counter()
        if active is not None:
            active['attempts'] += 1
        status = 'success'
        error = None
        response = None
        try:
            if active is not None and active['recorder']:
                recorder = active['recorder']
                actual_messages = args[0] if args else kwargs.get('messages', [])
                recorder.record('model_attempt_started', call_id=active['call_id'],
                    attempt=active['attempts'], context=active['context'],
                    messages=actual_messages if recorder.save_prompts else None,
                    request_options=clean_config(getattr(self.config, 'model_kwargs', {}) | kwargs))
            start = time.perf_counter()
            response = function(self, *args, **kwargs)
            if active is not None:
                active['provider_response'] = response.model_dump() if hasattr(response, 'model_dump') else response
            return response
        except BaseException as exc:
            status, error = 'error', type(exc).__name__
            raise
        finally:
            elapsed = time.perf_counter() - start
            if active is not None:
                active['request_seconds'] += elapsed
                if active['recorder']:
                    active['recorder'].record('model_attempt', call_id=active['call_id'],
                        attempt=active['attempts'], status=status, error_type=error,
                        request_seconds=elapsed, context=active['context'],
                        provider_usage=normalize_usage((active.get('provider_response') or {}).get('usage'))
                            if status == 'success' else None)
    return wrapped


def log_model_query(function):
    @wraps(function)
    def wrapped(self, messages, *args, **kwargs):
        start = time.perf_counter()
        context = call_context()
        recorder = self.__dict__.get('_experiment_recorder')
        active = {'call_id': uuid.uuid4().hex, 'attempts': 0, 'request_seconds': 0.0,
                  'recorder': recorder, 'context': context}
        token = _active_call.set(active)
        result, error, status = None, None, 'success'
        try:
            if recorder:
                # The messages themselves are saved once, on model_attempt_started.
                recorder.record('model_query_started', call_id=active['call_id'], context=context,
                    model=self.config.model_name,
                    prompt_sha256=hashlib.sha256(json.dumps(messages, sort_keys=True, default=str).encode()).hexdigest(),
                    prompt_characters=sum(len(str(m.get('content', ''))) for m in messages))
            result = function(self, messages, *args, **kwargs)
            return result
        except BaseException as exc:
            status, error = 'error', type(exc).__name__
            raise
        finally:
            _active_call.reset(token)
            response = (result.get('extra') or {}).get('response') if isinstance(result, dict) else None
            if not isinstance(response, dict):
                response = active.get('provider_response')
            response = response if isinstance(response, dict) else {}
            usage = normalize_usage(response.get('usage'))
            record = {**usage, 'call_id': active['call_id'], 'status': status, 'error_type': error,
                      'phase': context.get('phase', 'unclassified'), 'context': context,
                      'model_role': self.__dict__.get('_experiment_role'),
                      'model': self.config.model_name, 'provider_model': response.get('model'),
                      'provider_request_id': response.get('id'), 'system_fingerprint': response.get('system_fingerprint'),
                      'provider_metrics': clean({k: response[k] for k in ['metrics', 'timings', 'performance', 'duration'] if k in response}),
                      'attempts': active['attempts'], 'request_seconds': active['request_seconds'],
                      'elapsed_seconds': time.perf_counter() - start,
                      'output_text': result.get('content') if isinstance(result, dict) else None}
            model_metrics(self).add(record)
            if recorder:
                recorder.record('model_query_finished', **record)
                if status == 'success' and context.get('phase') == 'reward' and usage['cache_read_input_tokens'] is None:
                    with _state_lock:
                        first = not self.__dict__.get('_warned_missing_cache_stats', False)
                        self._warned_missing_cache_stats = True
                    if first:
                        recorder.record('cache_reporting_unavailable', model=self.config.model_name)
                        logging.getLogger(__name__).warning(
                            'Reward endpoint omitted cached-input statistics; recording unknown values. '
                            'For vLLM chat responses, enable prompt-token details on the server.'
                        )
    return wrapped


class RecordedEnvironment:
    def __init__(self, environment, recorder):
        self.wrapped_environment = environment
        self.recorder = recorder

    def __getattr__(self, name):
        return getattr(self.wrapped_environment, name)

    def execute(self, command, *args, **kwargs):
        start = time.perf_counter()
        result, error = None, None
        call_id = uuid.uuid4().hex
        self.recorder.record('tool_started', call_id=call_id, command=command, context=call_context())
        try:
            result = self.wrapped_environment.execute(command, *args, **kwargs)
            return result
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            self.recorder.record('tool_finished', call_id=call_id, context=call_context(),
                duration_seconds=time.perf_counter()-start, error_type=error, result=result)


def write_run_manifest(output, config, **metadata):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[3]
    run_id = uuid.uuid4().hex
    def git(*args):
        p = subprocess.run(['git', *args], cwd=root, capture_output=True, text=True, encoding='utf-8')
        return p.stdout.strip() if p.returncode == 0 else None
    files = sorted((root / 'src/minisweagent').rglob('*.py'))
    sources = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    archive = output / f'source.{run_id}.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, p.relative_to(root).as_posix())
    packages = {}
    for name in ['mini-swe-agent', 'litellm', 'openai', 'pydantic', 'datasets', 'numpy']:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    data = {'schema_version': SCHEMA_VERSION, 'run_id': run_id,
            'started_utc': datetime.now(timezone.utc).isoformat(),
            'git_commit': git('rev-parse', 'HEAD'), 'git_branch': git('branch', '--show-current'),
            'git_status': git('status', '--short'), 'source_sha256': sources,
            'source_archive': archive.name, 'python': platform.python_version(),
            'platform': platform.platform(), 'packages': packages,
            'python_random_state': random.getstate(),
            'config': clean_config(config), 'metadata': clean_config(metadata)}
    path = output / f'run_manifest.{run_id}.json'
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    return {'run_id': run_id, 'manifest': path.name}


def snapshot_server_metrics(recorder, endpoints, when):
    """Optional aggregate server snapshots; never equate these to task GPU time."""
    if not endpoints:
        return
    import requests
    for name, url in endpoints.items():
        try:
            response = requests.get(url, timeout=3)
            response.raise_for_status()
            recorder.record('server_metrics_snapshot', name=name, when=when,
                            endpoint=clean_config({'api_url': url})['api_url'],
                            metrics=response.text, scope='server_aggregate')
        except requests.RequestException as exc:
            recorder.record('server_metrics_unavailable', name=name, when=when,
                            error_type=type(exc).__name__)

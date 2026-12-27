"""Exercise real runner persistence with local deterministic stand-ins."""
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import yaml

from minisweagent.agents.tree_search_agent import TreeSearchAgentConfig
from minisweagent.agents.tree_search_node import TreeSearchNode
from minisweagent.utils.experiment_logging import inference_context, ExperimentRecorder, snapshot_server_metrics


class DummyConfig:
    def model_dump(self):
        return {'model_name': 'fake', 'api_key': 'do-not-save'}


class DummyModel:
    def __init__(self):
        self.config = DummyConfig()
        self.config.model_name = 'fake'
        self.n_calls = self.cost = self.input_tokens = self.output_tokens = 0


class FakeAgent:
    def __init__(self, model, env, reward_model, **kwargs):
        self.model, self.env, self.reward_model = model, env, reward_model
        self.config = TreeSearchAgentConfig(**kwargs)
        self.tree_root = TreeSearchNode(None)
        self.messages, self.rtv = [], []
        self.stop_reason, self.n_expanded = 'budget', 49

    def run(self, task):
        return 'Submitted', 'diff --git a/file.py b/file.py\n'


def setup(monkeypatch):
    from minisweagent.run.extra import swebench_ts as runner
    config = yaml.safe_load(Path('src/minisweagent/config/extra/sb_no_iterations.yaml').read_text())
    env = SimpleNamespace(config=DummyConfig())
    monkeypatch.setattr(runner, 'get_model', lambda **kwargs: DummyModel())
    monkeypatch.setattr(runner, 'get_sb_environment', lambda *args, **kwargs: env)
    monkeypatch.setattr(runner, 'ProgressTrackingAgent', FakeAgent)
    return runner, config


def test_runner_retains_attempts_and_usage_metadata(tmp_path, monkeypatch):
    runner, config = setup(monkeypatch)
    instance = {'instance_id': 'test-task', 'problem_statement': 'fix a bug'}
    for _ in range(2):
        status, _ = runner.process_instance(instance, tmp_path, config, Mock())
        assert status == 'Submitted'
    directory = tmp_path / 'test-task'
    assert len(list(directory.glob('telemetry.*.jsonl.gz'))) == 2
    assert len(list(directory.glob('test-task.traj.*.json.gz'))) == 2
    assert len(list(tmp_path.glob('run_manifest.*.json'))) == 1
    data = json.loads((directory / 'test-task.traj.json').read_text())
    info = data['info']
    assert info['experiment']['stop_reason'] == 'budget'
    assert info['experiment']['wall_time_seconds'] >= 0
    assert 'do-not-save' not in json.dumps(data)
    for path in info['experiment']['artifacts'].values():
        assert (directory / path).exists()
    with gzip.open(directory / info['experiment']['telemetry_file'], 'rt', encoding='utf-8') as f:
        events = [json.loads(line) for line in f]
    assert events[0]['event'] == 'task_started'
    assert events[-1]['event'] == 'task_finished'


def test_failed_initialization_does_not_archive_a_previous_attempts_tree(tmp_path, monkeypatch):
    runner, config = setup(monkeypatch)
    directory = tmp_path / 'test-task'
    directory.mkdir()
    (directory / 'test-task.tree.json').write_text('{"old": true}')
    (directory / 'experiment.log').write_text('old attempt')
    monkeypatch.setattr(runner, 'get_model', Mock(side_effect=RuntimeError('test model init failure')))
    instance = {'instance_id': 'test-task', 'problem_statement': 'fix a bug'}
    status, _ = runner.process_instance(instance, tmp_path, config, Mock())
    assert status == 'RuntimeError'
    data = json.loads((directory / 'test-task.traj.json').read_text())
    assert list(data['info']['experiment']['artifacts']) == ['traj']
    assert not list(directory.glob('test-task.tree.*.json.gz'))
    assert data['info']['experiment']['text_log'] is None
    assert not list(directory.glob('experiment.*.log.gz'))
    assert 'traceback' in data['info']


def test_optional_server_snapshot_is_explicitly_aggregate(tmp_path, monkeypatch):
    import requests
    response = Mock()
    response.text = 'vllm:prefix_cache_hits_total 12\n'
    monkeypatch.setattr(requests, 'get', lambda *args, **kwargs: response)
    recorder = ExperimentRecorder(tmp_path)
    snapshot_server_metrics(recorder, {'reward': 'http://localhost:3000/metrics'}, 'before')
    with gzip.open(recorder.path, 'rt', encoding='utf-8') as f:
        event = json.loads(next(f))
    assert event['scope'] == 'server_aggregate'
    assert event['when'] == 'before'
    assert 'prefix_cache_hits' in event['metrics']


def test_snapshot_failure_is_recorded_without_failing_the_experiment(tmp_path, monkeypatch):
    import requests
    monkeypatch.setattr(requests, 'get', Mock(side_effect=requests.ConnectionError()))
    recorder = ExperimentRecorder(tmp_path)
    snapshot_server_metrics(recorder, {'reward': 'http://localhost:3000/metrics'}, 'after')
    with gzip.open(recorder.path, 'rt', encoding='utf-8') as f:
        event = json.loads(next(f))
    assert event['event'] == 'server_metrics_unavailable'


def test_manifest_records_command_line_model_overrides(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from minisweagent.run.extra import swebench_ts as runner
    config = Path('src/minisweagent/config/extra/sb_no_iterations.yaml').resolve()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, 'load_dataset', lambda *args, **kwargs: [])
    result = CliRunner().invoke(runner.app, [
        '--config', str(config), '--output', 'out', '--model', 'override/model', '--model-class', 'litellm'])
    assert result.exit_code == 0, result.output
    manifest = json.loads(next((tmp_path / 'out').glob('run_manifest.*.json')).read_text(encoding='utf-8'))
    assert manifest['config']['model']['model_name'] == 'override/model'
    assert manifest['config']['model']['model_class'] == 'litellm'

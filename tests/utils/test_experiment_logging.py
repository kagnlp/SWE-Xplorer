"""Telemetry tests use deterministic responses and never contact an API."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import zipfile

import pytest
from pydantic import BaseModel

from minisweagent.agents.reward_model import RewardModel
from minisweagent.agents.tree_search_node import TreeSearchNode
from minisweagent.utils.experiment_logging import (
    ExperimentRecorder, RecordedEnvironment, UsageMetrics, clean_config, inference_context,
    log_model_attempt, log_model_query, model_stats, normalize_usage, write_run_manifest,
)


class Config(BaseModel):
    model_name: str = 'test/Qwen'
    model_kwargs: dict = {}


class ToyModel:
    def __init__(self, *, cached=60, failures=0):
        self.config = Config()
        self.cost = self.n_calls = self.input_tokens = self.output_tokens = 0
        self.cached = cached
        self.failures = failures

    @log_model_attempt
    def _query(self, messages):
        if self.failures:
            self.failures -= 1
            raise RuntimeError('transient test failure')
        usage = {'prompt_tokens': 100, 'completion_tokens': 10, 'cost': .001}
        if self.cached is not None:
            usage['prompt_tokens_details'] = {'cached_tokens': self.cached}
        return {'model': 'test/Qwen', 'id': 'test-provider-id', 'usage': usage}

    @log_model_query
    def query(self, messages):
        for i in range(2):
            try:
                response = self._query(messages)
                break
            except RuntimeError:
                if i:
                    raise
        self.n_calls += 1
        self.cost += .001
        self.input_tokens += 100
        self.output_tokens += 10
        return {'content': '<score>80</score>', 'extra': {'response': response}}


def records(recorder):
    with gzip.open(recorder.path, 'rt', encoding='utf-8') as f:
        return [json.loads(line) for line in f]


@pytest.mark.parametrize('cached', [0, 60, None])
def test_cached_tokens_zero_and_unknown_are_distinct(tmp_path, cached):
    model = ToyModel(cached=cached)
    recorder = ExperimentRecorder(tmp_path)
    model._experiment_recorder = recorder
    with inference_context(phase='reward', node_id='node-1', criterion='consistency'):
        returned = model.query([{'role': 'user', 'content': 'shared prefix / instruction'}])
    assert returned['content'] == '<score>80</score>'
    events = records(recorder)
    assert 'messages' not in next(e for e in events if e['event'] == 'model_query_started')
    start = next(e for e in events if e['event'] == 'model_attempt_started')
    finish = next(e for e in events if e['event'] == 'model_query_finished')
    assert start['messages'][0]['content'] == 'shared prefix / instruction'
    assert start['call_id'] == finish['call_id']
    assert finish['cache_read_input_tokens'] == cached
    assert finish['uncached_input_tokens'] == (100-cached if cached is not None else None)
    assert finish['context']['criterion'] == 'consistency'
    assert finish['attempts'] == 1
    assert finish['request_seconds'] >= 0
    assert finish['elapsed_seconds'] >= finish['request_seconds']
    stats = model_stats(model)['telemetry']
    assert stats['cache_read_input_tokens'] == cached
    assert stats['cache_reporting_complete'] == (cached is not None)
    assert stats['cache_hit_rate_on_reported_input'] == (cached/100 if cached is not None else None)


def test_partial_cache_reporting_does_not_treat_missing_as_zero(tmp_path):
    model = ToyModel(cached=60)
    model.query([])
    model.cached = None
    model.query([])
    stats = model_stats(model)['telemetry']
    assert stats['input_tokens'] == 200
    assert stats['input_tokens_with_cache_reporting'] == 100
    assert stats['cache_hit_rate_on_reported_input'] == .6
    assert not stats['cache_reporting_complete']


def test_retries_and_permanent_errors_are_recorded(tmp_path):
    model = ToyModel(failures=1)
    recorder = ExperimentRecorder(tmp_path)
    model._experiment_recorder = recorder
    model.query([])
    finish = [e for e in records(recorder) if e['event'] == 'model_query_finished'][-1]
    assert finish['attempts'] == 2
    assert finish['status'] == 'success'
    model.failures = 2
    with pytest.raises(RuntimeError):
        model.query([])
    finish = [e for e in records(recorder) if e['event'] == 'model_query_finished'][-1]
    assert finish['attempts'] == 2
    assert finish['status'] == 'error'
    assert finish['error_type'] == 'RuntimeError'
    assert finish['input_tokens'] is None
    assert model_stats(model)['telemetry']['failed_queries'] == 1


def test_threaded_reward_calls_keep_node_and_criterion_metadata(tmp_path):
    model = ToyModel()
    recorder = ExperimentRecorder(tmp_path)
    model._experiment_recorder = recorder
    reward = RewardModel(model)
    root = TreeSearchNode(None)
    nodes = []
    for i in range(2):
        n = TreeSearchNode({'thought': f'edit-{i}', 'command': 'edit file', 'type': 'edit'})
        n.observation = 'changed source'
        root.add_child(n)
        nodes.append(n)
    def evaluate(n):
        with inference_context(phase='reward', node_id=n.id, parent_id=root.id, expansion=10):
            return reward.compute_reward(n, 'fix issue', cmd_type='edit')
    with ThreadPoolExecutor(max_workers=2) as executor:
        scores = list(executor.map(evaluate, nodes))
    assert scores == pytest.approx([.8, .8])
    events = records(recorder)
    finished = [e for e in events if e['event'] == 'model_query_finished']
    assert len(finished) == 6
    for n in nodes:
        calls = [e for e in finished if e['context']['node_id'] == n.id]
        assert {e['context']['criterion'] for e in calls} == {'consistency', 'trajectory_alignment', 'specific'}
        assert all(e['context']['expansion'] == 10 for e in calls)
    assert [e['sequence'] for e in events] == list(range(1, len(events)+1))
    assert model_stats(model)['telemetry']['cache_read_input_tokens'] == 360


def test_missing_reward_cache_warning_is_logged_once(tmp_path):
    model = ToyModel(cached=None)
    recorder = ExperimentRecorder(tmp_path)
    model._experiment_recorder = recorder
    with inference_context(phase='reward'):
        for _ in range(3):
            model.query([])
    assert sum(e['event'] == 'cache_reporting_unavailable' for e in records(recorder)) == 1


def test_prompt_logging_can_be_disabled_without_losing_counts(tmp_path):
    recorder = ExperimentRecorder(tmp_path, save_prompts=False)
    model = ToyModel()
    model._experiment_recorder = recorder
    model.query([{'role': 'user', 'content': 'do not retain this input'}])
    events = records(recorder)
    assert next(e for e in events if e['event'] == 'model_attempt_started')['messages'] is None
    e = next(e for e in events if e['event'] == 'model_query_started')
    assert e['prompt_characters'] == len('do not retain this input')
    assert e['prompt_sha256']


def test_each_attempt_keeps_a_separate_log(tmp_path):
    a, b = ExperimentRecorder(tmp_path), ExperimentRecorder(tmp_path)
    a.record('first')
    b.record('second')
    assert a.path != b.path
    assert records(a)[0]['event'] == 'first'
    assert records(b)[0]['event'] == 'second'


def test_environment_records_success_and_failure_without_changing_result(tmp_path):
    recorder = ExperimentRecorder(tmp_path)
    result = {'returncode': 0, 'output': 'output'}
    wrapped = SimpleNamespace(execute=Mock(return_value=result), config='original config')
    env = RecordedEnvironment(wrapped, recorder)
    assert env.config == 'original config'
    assert env.execute('cat file', timeout=3) is result
    wrapped.execute.assert_called_once_with('cat file', timeout=3)
    wrapped.execute.side_effect = TimeoutError('test timeout')
    with pytest.raises(TimeoutError):
        env.execute('sleep')
    finished = [e for e in records(recorder) if e['event'] == 'tool_finished']
    assert finished[0]['result'] == result
    assert finished[1]['error_type'] == 'TimeoutError'


def test_manifest_archives_evaluated_source_and_redacts_configuration(tmp_path):
    data = write_run_manifest(tmp_path, {'model': {'model_kwargs': {'api_key': 'test-secret',
                              'api_base': 'https://user:password@example.org/v1?token=secret'}}}, instance_ids=['task'])
    manifest = json.loads((tmp_path / data['manifest']).read_text())
    assert manifest['git_commit']
    assert manifest['source_sha256']
    assert 'test-secret' not in json.dumps(manifest)
    assert manifest['config']['model']['model_kwargs']['api_base'] == 'https://example.org/v1'
    with zipfile.ZipFile(tmp_path / manifest['source_archive']) as archive:
        assert 'src/minisweagent/agents/tree_search_agent.py' in archive.namelist()
        assert not any(name.endswith('.env') for name in archive.namelist())


def test_litellm_adapter_retains_cache_details(tmp_path, monkeypatch):
    from litellm import ModelResponse
    from minisweagent.models.litellm_model import LitellmModel
    response = ModelResponse(model='test/Qwen', choices=[{'message': {'role': 'assistant', 'content': 'score'}}],
                             usage={'prompt_tokens': 100, 'completion_tokens': 10,
                                    'prompt_tokens_details': {'cached_tokens': 64}})
    monkeypatch.setattr('litellm.completion', lambda **kwargs: response)
    monkeypatch.setattr('litellm.cost_calculator.completion_cost', lambda *args, **kwargs: .001)
    model = LitellmModel(model_name='test/Qwen')
    model._experiment_recorder = ExperimentRecorder(tmp_path)
    assert model.query([{'role': 'user', 'content': 'prefix'}])['content'] == 'score'
    assert model_stats(model)['telemetry']['cache_read_input_tokens'] == 64


def test_openrouter_adapter_retains_cache_details(tmp_path, monkeypatch):
    from minisweagent.models.openrouter_model import OpenRouterModel
    response = {'model': 'test/model', 'choices': [{'message': {'content': 'answer'}}],
                'usage': {'prompt_tokens': 100, 'completion_tokens': 10, 'cost': .001,
                          'prompt_tokens_details': {'cached_tokens': 50}}}
    http = Mock()
    http.json.return_value = response
    monkeypatch.setattr('requests.post', lambda *args, **kwargs: http)
    model = OpenRouterModel(model_name='test/model')
    model._experiment_recorder = ExperimentRecorder(tmp_path)
    assert model.query([{'role': 'user', 'content': 'input'}])['content'] == 'answer'
    assert model_stats(model)['telemetry']['cache_read_input_tokens'] == 50


def test_summary_preserves_unknown_cache_and_separates_run_ids(tmp_path):
    import runpy
    summarize = runpy.run_path('scripts/summarize_experiment.py')['summarize']
    for name, run, cache in [('a', 'run-1', None), ('b', 'run-2', 60)]:
        directory = tmp_path / name
        directory.mkdir()
        telemetry = {'cache_read_input_tokens': cache, 'input_tokens_with_cache_reporting': 100,
                     'cache_reporting_complete': cache is not None}
        info = {'exit_status': 'Submitted', 'experiment': {'run_id': run},
                'model_stats': {'input_tokens': 100, 'telemetry': telemetry}}
        (directory / f'{name}.traj.json').write_text(json.dumps({'info': info}))
    report = summarize(tmp_path)['runs']
    assert set(report) == {'run-1', 'run-2'}
    assert report['run-1']['models']['model_stats']['known_cached_input_tokens'] is None
    assert report['run-2']['models']['model_stats']['cache_hit_rate_on_reported_input'] == .6


def test_logging_failure_never_reaches_the_run(tmp_path, monkeypatch, caplog):
    recorder = ExperimentRecorder(tmp_path)
    model = ToyModel()
    model._experiment_recorder = recorder
    env = RecordedEnvironment(SimpleNamespace(execute=lambda command: {'output': 'x', 'returncode': 0}), recorder)
    monkeypatch.setattr('minisweagent.utils.experiment_logging.gzip.open',
                        Mock(side_effect=OSError(28, 'No space left on device')))
    assert model.query([{'role': 'user', 'content': 'hi'}])['content'] == '<score>80</score>'
    assert env.execute('ls')['returncode'] == 0
    assert recorder.failed_records > 1
    assert sum('Could not write telemetry' in r.getMessage() for r in caplog.records) <= 1


def test_lone_surrogate_is_recorded_instead_of_dropped(tmp_path):
    recorder = ExperimentRecorder(tmp_path)
    recorder.record('reply', text='bad \ud83d')
    assert recorder.failed_records == 0
    assert records(recorder)[0]['text'].startswith('bad ')

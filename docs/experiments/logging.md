# Logging for the upcoming experiments

The tree-search SWE-bench runner now enables this logging automatically for
both iterative search and the continuous-frontier baseline. It does not launch
an experiment or change scoring, pruning priorities, or tournament decisions.
Per-call capture covers the OpenRouter and LiteLLM adapters used by the main
configuration, including the self-hosted Qwen evaluator.

## Artifacts

At the output root, each invocation writes:

- `run_manifest.<run_id>.json`: configuration with explicit credentials
  redacted, Git revision/dirty status, source hashes, Python/package versions,
  dataset/split/task IDs, configured worker count, execution style, shuffle
  seed, and the current Python random state.
- `source.<run_id>.zip`: the actual core Python sources, including uncommitted
  changes. This is needed because a Git revision alone cannot identify a dirty
  evaluated implementation. Environment files and API credentials are excluded.

Each task attempt receives a unique ID and a separate
`telemetry.<attempt_id>.jsonl.gz`. The stream is appended and closed after each
event, so completed events survive a later task error. If an event cannot be
written, the run continues: the first failure is logged as a warning and the
rest are only counted. Its records include:

- Model request inputs (saved once per attempt, on `model_attempt_started`),
  prompt hashes/character counts, final response text,
  provider usage, model/request IDs and available provider timing metadata.
- Input/output tokens, cached-input and cache-creation tokens when supplied,
  call latency, actual HTTP attempt counts, failures and retries.
- Model role and phase: action generation, reward evaluation, reconciliation,
  candidate summaries, tournament voting, or optional preprocessing.
- For reward calls: node ID, parent context, code-state ID, scoring criterion,
  retry, retained history length, parse result and any fallback score.
- Tool commands, outputs, return codes, exceptions, and durations. The optional
  similarity endpoint has separate attempt/latency/score events when used.
- Immutable expansion/node-score/selection events, frontier priorities and
  dropped IDs, iteration boundaries, reconciliation sources/output, tournament
  admission, pairings/winners, final submission and stopping reason.
- Cumulative coding/reward resource counters at search events. Final tree
  `order`/`itr` fields are no longer needed to infer creation chronology.

The regular `.traj.json`, `.tree.json`, `.rtv.json`, and `experiment.log` paths
remain available. Each fixer attempt also keeps compressed copies of its
artifacts and text log. `info.experiment` identifies the matching attempt,
manifest, telemetry stream, artifacts, stopping reason, and wall time. A failed
initialization does not relabel an earlier tree or text log as a new result.
Optional preprocessing has its own stream and usage, separate from fixer usage.

## Actual cache statistics require server reporting

Missing cached-input fields are saved as `null`, not zero. Aggregates record
how many queries supplied the fields and calculate the cache-hit rate only
over input with reported cache usage. Partial reporting is explicitly marked.
A reward endpoint that omits the fields produces a one-time warning and event.

For a vLLM server version supporting these options, enable:

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --enable-prefix-caching --enable-prompt-tokens-details
```

Keep your existing model/hardware/server arguments. These are server settings;
the client cannot manufacture `usage.prompt_tokens_details.cached_tokens`.
See the [official vLLM prefix-caching documentation](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/).

Prompt capture defaults to enabled. It can be disabled without losing usage
counters, but exact prompt replay will then be unavailable:

```yaml
telemetry:
  save_prompts: true
```

Optional server metrics can be captured before and after each fixer task:

```yaml
telemetry:
  save_prompts: true
  server_metrics:
    reward: http://YOUR_REWARD_SERVER:3000/metrics
```

These snapshots are labeled server aggregates. They may include other traffic
and must not be treated as per-task GPU time. Client request latency includes
transport/server work; total query latency also includes lock waiting and
retry delays. Sums across concurrent calls are not task wall time. GPU usage
and a measured monetary cost for local inference require server-side profiling;
they are not inferred from tokens or assigned a fabricated value.

## Inspect and summarize

```python
import gzip, json
with gzip.open('TASK_DIR/telemetry.ATTEMPT_ID.jsonl.gz', 'rt', encoding='utf-8') as f:
    events = [json.loads(line) for line in f]
calls = [e for e in events if e['event'] == 'model_query_finished']
```

```bash
python scripts/summarize_experiment.py output/verified.no_iterations.frontier4 \
  --output output/verified.no_iterations.frontier4/summary.json
```

The summary groups separate invocations by run ID and never merges cached
counts with missing cache statistics. Harness verdicts remain external
evaluation results, linked by task, candidate state, and submission; the agent
does not invent pass/fail verdicts for unevaluated patches.

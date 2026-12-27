# No-iteration baseline

See [experiment logging](logging.md) for the automatic per-call/search records,
code snapshots, and server settings needed to measure actual cache hits.

The baseline is continuous best-first search with at most four pending paths.
It uses the existing action generation, reward evaluation/shaping, frontier
priority calculation, patch augmentation, candidate seeding, and final
tournament. It adds no new scoring rule.

After each expansion it combines the pending frontier with the new eligible
children and retains the best four using the existing queue priorities. It
does not advance iterations, restrict depth by iteration, reconcile branches,
or switch to an iteration-specific convergence phase. The global depth limit
and remaining-budget prompt reminders still apply. Pruned paths remain in the
tree and patch archive; they cannot re-enter the active frontier, but their
edits can still supply candidates through the existing augmentation procedure.

The tournament runs when the overall budget is exhausted or the frontier is
empty. The existing `defer_termination: false` option also permits stopping
after the submission thresholds are met. The existing final-step reservation
is retained: a step limit of 50 reserves the last selection for submission.

## Configuration

Use `src/minisweagent/config/extra/sb_no_iterations.yaml`. It sets:

```yaml
agent:
  search_mode: continuous
  max_frontier_size: 4
  step_limit: 50
  depth_limit: 30
  branching_factor: 2
  selection_level: path
  reward_type: simple
  solution_selector: rtv
  augment_solutions: true
  defer_termination: true
  itr_limit: 0
  reconcile: false
  force_convergence: false
```

The preset preserves the main experiment's coding/retrieval/tournament prompt
templates, uses gpt-5-mini and the existing Qwen evaluator endpoint, and selects
the `simple` reward, as `swebench_ts.yaml` and the other `sb_*.yaml` ablations
do. Compare it only with runs that also used `simple` rewards. Inspect the model
endpoint before launching on another machine.

The existing frontier priority implementation is inherited, including its
current discount/window and `selection_level` behavior. This change does not
resolve discrepancies between historical evaluated versions and the current
repository. Save the exact evaluated revision and configuration for the new run.

Continuous mode can also be selected through `TreeSearchAgentConfig`; it records
`itr_limit=0`, `reconcile=false`, and `force_convergence=false` automatically.
The default remains `search_mode: iterative`, preserving existing runs.
Iterative checkpoint replay is intentionally rejected in continuous mode.

## Running

Use the existing tree-search runner and a separate output directory:

```bash
python -m minisweagent.run.extra.swebench_ts \
  --subset verified --split test \
  --config src/minisweagent/config/extra/sb_no_iterations.yaml \
  --output output/verified.no_iterations.frontier4 \
  --workers 1
```

This is an example command, not a launched experiment. The runner's environment
and preprocessing behavior is unchanged. Existing datasets, Docker images,
model credentials, and the self-hosted evaluator must be available as for the
main run. Do not reuse a previous run's output directory.

For a scheduling comparison, pair it with iterative search without
reconciliation using the same reward/model settings, prompts, depth limit,
candidate collection, tournament, and resource allowance. Report actual usage
as well as the expansion limit; a shared expansion limit is not a token match.

## Verification

`tests/agents/test_continuous_tree_search.py` exercises queue overflow, inherited
path/node scoring, archive preservation, depth eligibility, stopping, tournament
handoff, configuration validation, and the multi-step controller loop. These
tests use in-memory scored trees and make no model/container requests.

```bash
python -m pytest tests/agents/test_continuous_tree_search.py -q
```

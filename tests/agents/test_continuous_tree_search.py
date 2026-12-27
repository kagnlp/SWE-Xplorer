"""Controller tests use scored in-memory trees, with no model or shell calls."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml
from pydantic import ValidationError

from minisweagent.agents.default import LimitsExceeded, Submitted
from minisweagent.agents.frontier import Frontier
from minisweagent.agents.tree_search_agent import TreeSearchAgent, TreeSearchAgentConfig
from minisweagent.agents.tree_search_node import TreeSearchNode
from minisweagent.utils.experiment_logging import ExperimentRecorder
import gzip
import json


def config(**overrides):
    data = yaml.safe_load(Path("src/minisweagent/config/extra/sb_no_iterations.yaml").read_text())
    return TreeSearchAgentConfig(**(data["agent"] | overrides))


def child(parent, score, *, terminal=False, level=None):
    node = TreeSearchNode({"command": "echo done" if terminal else "cat file.py",
                           "thought": "inspect file", "type": "submit" if terminal else "read",
                           "extra": None})
    parent.add_child(node)
    if level is not None:
        node.level = level
    node.raw_value = node.value = node.merged_value = score
    node.commit = "edited" if terminal else "initial"
    node.state_hash = node.id
    node.is_terminating = terminal
    node.observation = "diff --git a/file.py b/file.py\n" if terminal else "file contents"
    return node


def agent(**overrides):
    # Skip retrieval/environment initialization: test the actual controller on
    # an in-memory tree, rather than making calls to a model or a container.
    a = object.__new__(TreeSearchAgent)
    a.config = config(**overrides)
    a.env = SimpleNamespace(config=SimpleNamespace(clean_start=False))
    a.tree_node = a.tree_root = TreeSearchNode(None)
    a.tree_node.commit = "initial"
    a.tree_node.visits = 1
    a.frontier = Frontier(budget=a.config.max_frontier_size)
    a.n_expanded = a.n_submissions = a.n_backtracks = a.n_actions = 0
    a.itr = 1
    a.mode = "evaluation"
    a.node_map = {a.tree_root.id: a.tree_root}
    a.all_node_map = dict(a.node_map)
    a.terminating_nodes = {}
    a.rtv = []
    a.messages = []
    a.extra_template_vars = {}
    a._backtrack = Mock()
    a._update_iteration = Mock(side_effect=AssertionError("Iteration boundary reached"))
    a._coalesce_dual_nodes = Mock(side_effect=AssertionError("Reconciliation reached"))
    return a


def test_continuous_configuration_records_disabled_iteration_features():
    c = config(reconcile=True, force_convergence=True, itr_limit=4)
    assert (c.itr_limit, c.reconcile, c.force_convergence) == (0, False, False)
    assert c.max_frontier_size == 4
    assert c.reward_type == "simple"
    assert c.selection_level == "path"
    assert c.solution_selector == "rtv"


def test_iterative_defaults_are_preserved():
    c = config(search_mode="iterative", itr_limit=4, reconcile=True, force_convergence=True)
    assert (c.itr_limit, c.reconcile, c.force_convergence) == (4, True, True)


@pytest.mark.parametrize("size", [0, -1, 2.5, True])
def test_invalid_frontier_size_is_rejected(size):
    with pytest.raises(ValidationError):
        config(max_frontier_size=size)


@pytest.mark.parametrize("limit", [0, -1])
def test_continuous_requires_finite_positive_budget(limit):
    with pytest.raises(ValidationError):
        config(step_limit=limit)


def test_overflow_keeps_best_four_across_old_and_new_paths():
    a = agent()
    nodes = [child(a.tree_root, score) for score in [.1, .8, .3, .7, .2, .9, .4, .6]]
    for group in [nodes[:3], nodes[3:6], nodes[6:]]:
        a._update_frontier(group)
        assert a.frontier.length() <= 4
    assert {n.id for _, n in a.frontier.queue} == {nodes[i].id for i in [1, 3, 5, 7]}
    # Queue pruning does not hide patches or remove nodes from the search tree.
    assert all(n.visible for n in nodes)
    assert len(a.tree_root.children) == 8


def test_cap_uses_inherited_path_scoring_instead_of_last_node_score():
    a = agent(max_frontier_size=1)
    weak_parent = child(a.tree_root, .1)
    strong_parent = child(a.tree_root, .9)
    high_last_score = child(weak_parent, .8)
    low_last_score = child(strong_parent, .7)
    assert low_last_score.get_path_value(.3, max_steps=4) > high_last_score.get_path_value(.3, max_steps=4)
    a._update_frontier([high_last_score, low_last_score])
    assert a.frontier.pop()[1] is low_last_score


def test_node_selection_setting_is_also_preserved():
    a = agent(selection_level="node", max_frontier_size=1)
    nodes = [child(a.tree_root, s) for s in [.4, .9]]
    a._update_frontier(nodes)
    assert a.frontier.pop()[1] is nodes[1]


def test_pending_paths_are_unique_and_exclude_terminal_and_ineligible_nodes():
    a = agent()
    valid = child(a.tree_root, .5)
    terminal = child(a.tree_root, 1, terminal=True)
    executed = child(a.tree_root, 1)
    executed.executed = True
    invisible = child(a.tree_root, 1)
    invisible.visible = False
    too_deep = child(a.tree_root, 1, level=a.config.depth_limit)
    unscored = child(a.tree_root, 1)
    unscored.merged_value = None
    a._update_frontier([valid, valid, terminal, executed, invisible, too_deep, unscored])
    a._update_frontier([valid])
    assert a.frontier.length() == 1
    assert a.frontier.pop()[1] is valid


def test_continuous_selection_has_no_iteration_depth_cutoff_or_boundary():
    a = agent()
    deep = child(a.tree_root, .9, level=20)
    a.n_expanded = 20  # An iteration boundary in the old controller.
    assert a._select() is deep
    a._backtrack.assert_called_once_with(deep)
    a._update_iteration.assert_not_called()
    a._coalesce_dual_nodes.assert_not_called()
    assert a.itr == 1


@pytest.mark.parametrize("reason", ["budget", "empty", "submissions"])
def test_search_finishes_through_existing_candidate_collection_and_tournament(reason):
    a = agent(defer_termination=reason != "submissions")
    candidate = child(a.tree_root, .7, terminal=True)
    a.all_node_map[candidate.id] = candidate
    a.terminating_nodes[candidate.state_hash] = [candidate]
    a._generate_terminating_nodes = Mock()
    a._recursive_tournament_voting = Mock(return_value=candidate)
    if reason == "budget":
        a.n_expanded = a.config.step_limit - 1
        child(a.tree_root, .9)
    elif reason == "submissions":
        a.n_submissions = a.config.sub_thres
        child(a.tree_root, .9)
    assert a._select() is candidate
    a._generate_terminating_nodes.assert_called_once()
    a._recursive_tournament_voting.assert_called_once_with([candidate])
    assert a.frontier.empty()


def test_pruned_edited_path_is_retained_for_existing_solution_augmentation():
    a = agent()
    nodes = [child(a.tree_root, s) for s in [.1, .5, .6, .7, .8]]
    edited = nodes[0]
    edited.commit = "edited"
    a.all_node_map.update({n.id: n for n in nodes})
    a._update_frontier(nodes)
    assert edited not in [n for _, n in a.frontier.queue]
    assert edited in a._get_all_unique_edit_paths()


def test_no_patch_and_invalid_forced_submit_exits_instead_of_looping():
    a = agent()
    a.n_expanded = a.config.step_limit - 1
    a._generate_terminating_nodes = Mock()
    a._make_terminating_action = Mock(return_value=child(a.tree_root, 0))
    with pytest.raises(LimitsExceeded):
        a._select()
    a._make_terminating_action.assert_called_once()


def test_valid_forced_candidate_is_scored_and_uses_existing_tournament():
    a = agent()
    a.n_expanded = a.config.step_limit - 1
    a._generate_terminating_nodes = Mock()
    candidate = child(a.tree_root, .6, terminal=True)
    candidate.raw_value = None

    def create(_):
        a.all_node_map[candidate.id] = candidate
        return candidate

    def evaluate(node):
        node.raw_value = .6
        return .6

    a._make_terminating_action = Mock(side_effect=create)
    a._evaluate_node = Mock(side_effect=evaluate)
    a._recursive_tournament_voting = Mock(return_value=candidate)
    assert a._select() is candidate
    a._evaluate_node.assert_called_once_with(candidate)
    a._recursive_tournament_voting.assert_called_once_with([candidate])


def test_continuous_mode_rejects_iterative_checkpoint_replay():
    a = agent()
    a.mode = "simulation"
    with pytest.raises(ValueError, match="checkpoint"):
        a._select()


def test_step_loop_obeys_budget_and_submits_tournament_winner():
    a = agent(step_limit=12)
    a.tree_root.visits = 0
    a._process_nodes = lambda nodes: nodes
    generated, tournament_pools = [], []
    winner = None

    def generate(_):
        nonlocal winner
        parent = a.tree_node
        nodes = [child(parent, .7), child(parent, .6)]
        # _update_tree will attach generated nodes, just as in production.
        parent.children.clear()
        if winner is None:
            winner = child(parent, .9, terminal=True)
            nodes.append(winner)
            parent.children.clear()
        a.node_map.update({n.id: n for n in nodes})
        a.all_node_map.update({n.id: n for n in nodes})
        generated.append(parent.id)
        return nodes

    def tournament(pool):
        tournament_pools.append(pool)
        return winner

    a._generate_new_nodes = generate
    a._generate_terminating_nodes = Mock()
    a._recursive_tournament_voting = tournament
    a._stage_to_main_branch = Mock()
    with pytest.raises(Submitted):
        for _ in range(13):
            a.step()
            assert a.frontier.length() <= 4
    assert len(generated) == 12
    assert a.n_expanded == 11  # Final submission is the reserved last step.
    assert tournament_pools == [[winner]]
    assert winner.is_submission
    a._stage_to_main_branch.assert_called_once()
    a._update_iteration.assert_not_called()
    a._coalesce_dual_nodes.assert_not_called()


def test_frontier_events_keep_immutable_pruning_decisions(tmp_path):
    a = agent()
    a.experiment_recorder = ExperimentRecorder(tmp_path)
    nodes = [child(a.tree_root, s) for s in [.1, .5, .6, .7, .8]]
    a._update_frontier(nodes)
    nodes[0].order = 999  # Later tree changes cannot overwrite the event.
    with gzip.open(a.experiment_recorder.path, 'rt', encoding='utf-8') as f:
        events = [json.loads(line) for line in f]
    event = next(e for e in events if e['event'] == 'frontier_pruned')
    assert event['expansion'] == 0
    assert event['cap'] == 4
    assert event['dropped_node_ids'] == [nodes[0].id]
    assert len(event['retained']) == 4


@pytest.mark.parametrize("expanded, itr, expected", [
    (49, 5, "budget"), (45, 5, "iteration_limit"), (20, 2, "submission_threshold"),
])
def test_iterative_stop_reason_names_the_actual_cause(expanded, itr, expected):
    a = agent(search_mode="iterative", itr_limit=4)
    candidate = child(a.tree_root, .7, terminal=True)
    a.all_node_map[candidate.id] = candidate
    a.terminating_nodes[candidate.state_hash] = [candidate]
    a.n_submissions = a.config.sub_thres
    a.n_expanded, a.itr = expanded, itr
    a._generate_terminating_nodes = Mock()
    a._recursive_tournament_voting = Mock(return_value=candidate)
    assert a._get_best_terminating_node() is candidate
    assert a.stop_reason == expected


def test_long_history_is_summarized_with_its_node_in_the_context(tmp_path, monkeypatch):
    from minisweagent.utils.experiment_logging import call_context
    monkeypatch.chdir(tmp_path)  # _summarize writes debug_summary.json here
    a = object.__new__(TreeSearchAgent)
    a.task = "fix a bug"
    seen = []

    def query(messages):
        seen.append(call_context())
        return {"content": " short summary "}

    a.model = SimpleNamespace(query=query)
    assert a._summarize([{"role": "user", "content": "old step"}], node_id="n1") == "short summary"
    assert seen == [{"phase": "context_summary", "node_id": "n1"}]

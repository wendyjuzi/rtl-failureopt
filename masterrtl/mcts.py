from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from .policy import CandidateAction, LLMPolicyMock, unique_actions
from .types import Evaluation

EvaluateFn = Callable[[str], Evaluation]


@dataclass
class SearchNode:
    code: str
    parent: Optional["SearchNode"] = None
    action_name: str = "root"
    visits: int = 0
    value_sum: float = 0.0
    children: List["SearchNode"] = field(default_factory=list)
    unexpanded_actions: List[CandidateAction] = field(default_factory=list)
    evaluation: Evaluation | None = None

    @property
    def q_value(self) -> float:
        if self.visits == 0:
            return 0.0
        return self.value_sum / self.visits

    def ucb_score(self, exploration: float) -> float:
        if self.parent is None:
            return self.q_value
        if self.visits == 0:
            return float("inf")
        return self.q_value + exploration * math.sqrt(
            math.log(max(1, self.parent.visits)) / self.visits
        )


@dataclass
class MCTSConfig:
    iterations: int = 100
    rollout_depth: int = 3
    exploration: float = 1.2
    max_actions_per_expand: int = 6
    seed: int = 42


class MCTSOptimizer:
    def __init__(
        self,
        config: MCTSConfig,
        evaluate: EvaluateFn,
        policy: LLMPolicyMock,
        global_failure_patterns: set[str] | None = None,
    ) -> None:
        self.config = config
        self.evaluate = evaluate
        self.policy = policy
        self.rng = random.Random(config.seed)
        self.global_failure_patterns = global_failure_patterns or set()

    def search(self, initial_code: str) -> SearchNode:
        root = SearchNode(code=initial_code)
        root.evaluation = self.evaluate(root.code)
        root.unexpanded_actions = self._generate_actions(
            root.code, set(root.evaluation.failure_patterns) if root.evaluation else set()
        )

        for _ in range(self.config.iterations):
            leaf = self._select(root)
            expanded = self._expand(leaf)
            value = self._simulate(expanded)
            self._backprop(expanded, value)
        return root

    def _select(self, node: SearchNode) -> SearchNode:
        current = node
        while True:
            if current.unexpanded_actions:
                return current
            if not current.children:
                return current
            current = max(current.children, key=lambda c: c.ucb_score(self.config.exploration))

    def _expand(self, node: SearchNode) -> SearchNode:
        if not node.unexpanded_actions:
            return node
        action = node.unexpanded_actions.pop(0)
        child = SearchNode(code=action.transformed_code, parent=node, action_name=action.name)
        child.evaluation = self.evaluate(child.code)
        child.unexpanded_actions = self._generate_actions(
            child.code, set(child.evaluation.failure_patterns) if child.evaluation else set()
        )
        node.children.append(child)
        return child

    def _simulate(self, node: SearchNode) -> float:
        if node.evaluation is None:
            node.evaluation = self.evaluate(node.code)
        best = node.evaluation.reward
        cur = node.code
        for _ in range(self.config.rollout_depth):
            cands = unique_actions(
                self.policy.propose(cur, max_actions=self.config.max_actions_per_expand // 2)
            )
            if not cands:
                break
            action = self.rng.choice(cands)
            cur = action.transformed_code
            ev = self.evaluate(cur)
            best = max(best, ev.reward)
        return best

    def _backprop(self, node: SearchNode, value: float) -> None:
        cur: SearchNode | None = node
        while cur is not None:
            cur.visits += 1
            cur.value_sum += value
            cur = cur.parent

    def _generate_actions(self, code: str, local_patterns: set[str] | None = None) -> List[CandidateAction]:
        proposed = self.policy.propose(code, max_actions=self.config.max_actions_per_expand)
        repaired: list[CandidateAction] = []
        merged_patterns = set(self.global_failure_patterns)
        if local_patterns:
            merged_patterns.update(local_patterns)
        if hasattr(self.policy, "repair_from_patterns"):
            repaired = self.policy.repair_from_patterns(
                code,
                merged_patterns,
                max_actions=max(1, self.config.max_actions_per_expand // 2),
            )
        return unique_actions([*repaired, *proposed])[: self.config.max_actions_per_expand]

    @staticmethod
    def best_leaf(root: SearchNode) -> SearchNode:
        best_node = root
        best_reward = root.evaluation.reward if root.evaluation else float("-inf")
        stack = [root]
        while stack:
            cur = stack.pop()
            if cur.evaluation and cur.evaluation.reward > best_reward:
                best_reward = cur.evaluation.reward
                best_node = cur
            stack.extend(cur.children)
        return best_node

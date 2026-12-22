"""Task dependency graph with cycle and missing-dependency detection.

The graph is a pure data structure: it knows nothing about how tasks are run.
:mod:`planning.executor` uses :meth:`DAG.ready` to decide what can start next,
and :mod:`planning.planner` builds a DAG from a validated plan.

Dependency edges point from a task to the tasks it needs. A task may be added
before its dependencies exist (forward references are common when plans are
written top-down); :meth:`DAG.validate` reports any that never appear.
"""

from __future__ import annotations

import heapq
import logging
import math
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Mapping

logger = logging.getLogger(__name__)

_TASK_ID_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.\-]{0,127}$")


class DAGError(Exception):
    """Base class for invalid task graph operations."""


class DuplicateTaskError(DAGError):
    """Raised when a task id is registered more than once."""

    def __init__(self, task_id: str) -> None:
        super().__init__(f"task '{task_id}' is already registered")
        self.task_id = task_id


class UnknownTaskError(DAGError):
    """Raised when a lookup refers to a task that is not in the graph."""

    def __init__(self, task_id: str) -> None:
        super().__init__(f"unknown task '{task_id}'")
        self.task_id = task_id


class MissingDependencyError(DAGError):
    """Raised when tasks reference dependencies that were never added."""

    def __init__(self, missing: Mapping[str, Iterable[str]]) -> None:
        self.missing: dict[str, list[str]] = {
            task_id: sorted(deps) for task_id, deps in sorted(missing.items())
        }
        details = "; ".join(
            f"'{task_id}' needs {', '.join(repr(dep) for dep in deps)}"
            for task_id, deps in self.missing.items()
        )
        super().__init__(f"unknown dependencies: {details}")


class CycleError(DAGError):
    """Raised when the graph contains a dependency cycle.

    ``cycle`` lists the task ids along the loop, with the first id repeated at
    the end, e.g. ``['a', 'b', 'a']`` meaning ``a`` depends on ``b`` which
    depends on ``a``.
    """

    def __init__(self, cycle: list[str]) -> None:
        if len(cycle) < 2 or cycle[0] != cycle[-1]:
            raise ValueError("a cycle must start and end with the same task id")
        self.cycle = list(cycle)
        super().__init__("dependency cycle detected: " + " -> ".join(self.cycle))


@dataclass(frozen=True, slots=True)
class Task:
    """A node in the graph.

    Attributes:
        id: Unique identifier of the task.
        dependencies: Ids of tasks that must settle before this one starts.
        payload: Free-form, JSON-like data the handler can read.
        required: When False, failure of this task does not block dependents.
            Cancellation always propagates regardless of this flag.
        timeout: Per-attempt timeout in seconds; ``None`` defers to the executor.
        max_retries: Retry count override; ``None`` defers to the executor.
    """

    id: str
    dependencies: tuple[str, ...] = ()
    payload: dict[str, Any] = field(default_factory=dict)
    required: bool = True
    timeout: float | None = None
    max_retries: int | None = None


def _check_task_id(task_id: Any) -> str:
    if not isinstance(task_id, str) or not _TASK_ID_RE.match(task_id):
        raise ValueError(
            f"invalid task id {task_id!r}: use 1-128 letters, digits, '_', '.', '-' "
            "and start with a letter, digit or underscore"
        )
    return task_id


def _normalize_dependencies(task_id: str, dependencies: Iterable[Any]) -> tuple[str, ...]:
    if isinstance(dependencies, str):
        raise TypeError("dependencies must be an iterable of task ids, not a bare string")
    normalized: list[str] = []
    for dep in dependencies:
        dep_id = _check_task_id(dep)
        if dep_id == task_id:
            raise CycleError([task_id, task_id])
        if dep_id not in normalized:
            normalized.append(dep_id)
    return tuple(normalized)


def _check_timeout(timeout: Any) -> float | None:
    if timeout is None:
        return None
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise ValueError("timeout must be a positive number of seconds or None")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a positive, finite number of seconds")
    return float(timeout)


def _check_max_retries(max_retries: Any) -> int | None:
    if max_retries is None:
        return None
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError("max_retries must be a non-negative integer or None")
    return max_retries


class DAG:
    """Mutable directed graph of tasks with dependency edges.

    Tasks keep insertion order; every ordering the graph produces breaks ties
    by that order, so results are deterministic for the same construction.
    """

    def __init__(self) -> None:
        self._tasks: dict[str, Task] = {}

    def __len__(self) -> int:
        return len(self._tasks)

    def __contains__(self, task_id: object) -> bool:
        return task_id in self._tasks

    def __iter__(self) -> Iterator[Task]:
        return iter(list(self._tasks.values()))

    def __repr__(self) -> str:
        return f"DAG(tasks={len(self._tasks)})"

    @property
    def ids(self) -> list[str]:
        """Task ids in insertion order."""
        return list(self._tasks)

    def get(self, task_id: str) -> Task:
        """Return the task with ``task_id`` or raise :class:`UnknownTaskError`."""
        try:
            return self._tasks[task_id]
        except KeyError:
            raise UnknownTaskError(task_id) from None

    def add_task(
        self,
        task_id: str,
        dependencies: Iterable[str] = (),
        *,
        payload: Mapping[str, Any] | None = None,
        required: bool = True,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> Task:
        """Register a task.

        Duplicate dependencies are collapsed, keeping first-seen order. A task
        that depends on itself raises :class:`CycleError` immediately; longer
        cycles are reported by :meth:`validate`.
        """
        checked_id = _check_task_id(task_id)
        if checked_id in self._tasks:
            raise DuplicateTaskError(checked_id)
        deps = _normalize_dependencies(checked_id, dependencies)
        if not isinstance(required, bool):
            raise ValueError("required must be a bool")
        if payload is not None and not isinstance(payload, Mapping):
            raise ValueError("payload must be a mapping or None")
        task = Task(
            id=checked_id,
            dependencies=deps,
            payload=dict(payload or {}),
            required=required,
            timeout=_check_timeout(timeout),
            max_retries=_check_max_retries(max_retries),
        )
        self._tasks[checked_id] = task
        logger.debug("added task %s with dependencies %s", checked_id, list(deps))
        return task

    def missing_dependencies(self) -> dict[str, list[str]]:
        """Map each task to the dependency ids that are not registered."""
        missing: dict[str, list[str]] = {}
        for task in self._tasks.values():
            unknown = [dep for dep in task.dependencies if dep not in self._tasks]
            if unknown:
                missing[task.id] = unknown
        return missing

    def find_cycle(self) -> list[str] | None:
        """Return one dependency cycle as a closed id path, or ``None``.

        Uses an explicit stack, so very deep graphs do not hit the recursion
        limit. Unknown dependencies are ignored here; :meth:`validate` reports
        them separately.
        """
        state: dict[str, int] = {}  # 1 = on the current path, 2 = fully explored
        for root in self._tasks:
            if root in state:
                continue
            path = [root]
            state[root] = 1
            stack = [iter(self._tasks[root].dependencies)]
            while stack:
                dep = next(stack[-1], None)
                if dep is None:
                    stack.pop()
                    state[path.pop()] = 2
                    continue
                if dep not in self._tasks:
                    continue
                status = state.get(dep, 0)
                if status == 1:
                    start = path.index(dep)
                    return path[start:] + [dep]
                if status == 0:
                    state[dep] = 1
                    path.append(dep)
                    stack.append(iter(self._tasks[dep].dependencies))
        return None

    def validate(self) -> None:
        """Raise if any dependency is unknown or the graph has a cycle."""
        missing = self.missing_dependencies()
        if missing:
            raise MissingDependencyError(missing)
        cycle = self.find_cycle()
        if cycle is not None:
            raise CycleError(cycle)

    def topological_order(self) -> list[str]:
        """Return all task ids with every task after its dependencies.

        Among tasks that are simultaneously available, insertion order wins.
        """
        self.validate()
        position = {task_id: index for index, task_id in enumerate(self._tasks)}
        remaining = {task.id: len(task.dependencies) for task in self._tasks.values()}
        dependents = self._dependents_map()
        heap = [position[task_id] for task_id, count in remaining.items() if count == 0]
        heapq.heapify(heap)
        ids = list(self._tasks)
        order: list[str] = []
        while heap:
            current = ids[heapq.heappop(heap)]
            order.append(current)
            for child in dependents[current]:
                remaining[child] -= 1
                if remaining[child] == 0:
                    heapq.heappush(heap, position[child])
        if len(order) != len(self._tasks):  # unreachable: validate() already rejects cycles
            raise DAGError("internal error: topological ordering is incomplete")
        return order

    def dependents_of(self, task_id: str) -> list[str]:
        """Tasks that list ``task_id`` as a direct dependency, in insertion order."""
        self.get(task_id)
        return list(self._dependents_map().get(task_id, []))

    def transitive_dependents(self, task_id: str) -> set[str]:
        """Every task that directly or indirectly depends on ``task_id``."""
        self.get(task_id)
        dependents = self._dependents_map()
        seen: set[str] = set()
        queue = deque(dependents.get(task_id, []))
        while queue:
            child = queue.popleft()
            if child in seen:
                continue
            seen.add(child)
            queue.extend(dependents.get(child, []))
        return seen

    def blocked_by(self, failed: Iterable[str]) -> set[str]:
        """Tasks that cannot run because a failed task is upstream of them."""
        failed_ids = set(failed)
        blocked: set[str] = set()
        for task_id in failed_ids:
            blocked |= self.transitive_dependents(task_id)
        return blocked - failed_ids

    def ready(self, done: Iterable[str]) -> list[str]:
        """Tasks not in ``done`` whose dependencies are all in ``done``.

        Returned in insertion order. Callers decide whether ``done`` means
        succeeded, failed or cancelled; this method only checks membership.
        """
        settled = set(done)
        return [
            task.id
            for task in self._tasks.values()
            if task.id not in settled and all(dep in settled for dep in task.dependencies)
        ]

    def levels(self) -> list[list[str]]:
        """Group tasks into layers; every task sits one layer below its deepest dependency."""
        depth: dict[str, int] = {}
        for task_id in self.topological_order():
            deps = self._tasks[task_id].dependencies
            depth[task_id] = 1 + max((depth[dep] for dep in deps), default=-1)
        layers: list[list[str]] = []
        for task_id in self._tasks:
            index = depth[task_id]
            while len(layers) <= index:
                layers.append([])
            layers[index].append(task_id)
        return layers

    def critical_path(self) -> list[str]:
        """Longest dependency chain by task count, ordered upstream to downstream."""
        if not self._tasks:
            return []
        length: dict[str, int] = {}
        previous: dict[str, str | None] = {}
        for task_id in self.topological_order():
            best_dep: str | None = None
            best_len = 0
            for dep in self._tasks[task_id].dependencies:
                if length[dep] > best_len:
                    best_len = length[dep]
                    best_dep = dep
            length[task_id] = best_len + 1
            previous[task_id] = best_dep
        position = {task_id: index for index, task_id in enumerate(self._tasks)}
        tail = max(self._tasks, key=lambda tid: (length[tid], -position[tid]))
        path: list[str] = []
        node: str | None = tail
        while node is not None:
            path.append(node)
            node = previous[node]
        path.reverse()
        return path

    def _dependents_map(self) -> dict[str, list[str]]:
        dependents: dict[str, list[str]] = {task_id: [] for task_id in self._tasks}
        for task in self._tasks.values():
            for dep in task.dependencies:
                if dep in dependents:
                    dependents[dep].append(task.id)
        return dependents

"""One recipe format for every solver: a list of Operations sorted by step.

Each solver has an `operations_from_*` function that reads its solution, and
`replay` applies any recipe to a graph.
"""

import re
from dataclasses import dataclass
from typing import Iterable, List, Optional

import networkx as nx

import costs
import graph_utilities

LC = "LC"
CZ = "CZ"
F = "F"
DELETE = "DELETE"

_ALIASES = {"FUSION": F}
_TEXT = re.compile(r"\s*([A-Z]+)\(\s*(\d+)\s*(?:,\s*(\d+)\s*)?\)\s*")
_ILP_OPERATION = re.compile(r"y_(LC|CZ|F)_(\d+)_(\d+)(?:_(\d+))?")
_ILP_KEPT = re.compile(r"c_(\d+)")


@dataclass(frozen=True)
class Operation:
    """One step of a recipe. `j` is only used by CZ and F; F(i, j) fuses j into i."""

    kind: str
    step: int
    i: int
    j: Optional[int] = None

    def __post_init__(self):
        if self.kind not in (LC, CZ, F, DELETE):
            raise ValueError(f"Unknown operation: {self.kind!r}")
        if (self.j is not None) != (self.kind in (CZ, F)):
            raise ValueError(f"Wrong number of qubits for {self.kind}")

    def __str__(self):
        qubits = f"{self.i}" if self.j is None else f"{self.i},{self.j}"
        return f"{self.kind}({qubits})"

    @classmethod
    def parse(cls, text: str, step: int) -> "Operation":
        """Read an operation such as "CZ(1, 3)", "FUSION(0, 2)" or "LC(1)"."""
        match = _TEXT.fullmatch(text)
        if match is None:
            raise ValueError(f"Cannot read operation: {text!r}")
        kind, i, j = match.groups()
        return cls(
            _ALIASES.get(kind, kind), step, int(i), None if j is None else int(j)
        )


def parse_recipe(texts: Iterable[str]) -> List[Operation]:
    """Read a recipe stored as strings, as in mir_graphs/*.json."""
    return [Operation.parse(text, step) for step, text in enumerate(texts)]


def format_recipe(operations: Iterable[Operation]) -> str:
    return " ".join(str(op) for op in operations)


# ---------------------------------------------------------------- replay
def apply_operation(G: nx.Graph, op: Operation) -> nx.Graph:
    """Return a new graph with one operation applied."""
    if op.kind == CZ:
        return graph_utilities.cz_gate_toggle(G, op.i, op.j)
    if op.kind == F:
        return graph_utilities.f_gate(G, op.i, op.j)
    if op.kind == LC:
        return graph_utilities.local_complement(G, op.i)
    G = G.copy()
    G.remove_node(op.i)
    return G


def replay(operations: Iterable[Operation], initial_graph: nx.Graph) -> nx.Graph:
    """Apply a recipe to a graph. The initial graph is not changed."""
    G = initial_graph.copy()
    for op in operations:
        G = apply_operation(G, op)
    return G


# ---------------------------------------------------------------- cost
def success_probability(operations: Iterable[Operation]) -> float:
    kinds = [op.kind for op in operations]
    return costs.CZ_PROBABILITY ** kinds.count(CZ) * costs.F_PROBABILITY ** kinds.count(
        F
    )


# ---------------------------------------------------------------- solver output
def operations_from_values(values: dict) -> List[Operation]:
    """Read an ILP solution given as {variable name: value}.

    Unused solver variables may be missing or None; they are ignored.
    """
    operations, deleted = [], []
    for name, value in values.items():
        if value is None:
            continue
        if value > 0.5:
            match = _ILP_OPERATION.fullmatch(name)
            if match:
                kind, step, i, j = match.groups()
                operations.append(
                    Operation(kind, int(step), int(i), None if j is None else int(j))
                )
        else:
            match = _ILP_KEPT.fullmatch(name)
            if match:
                deleted.append(int(match.group(1)))
    operations.sort(key=lambda op: op.step)
    return operations + _deletions(operations, deleted)


def operations_from_ilp(model) -> List[Operation]:
    """Read the recipe from a solved PuLP model."""
    return operations_from_values({v.name: v.varValue for v in model.variables()})


def operations_from_cpsat(solver, LC_vars, CZ_vars, F_vars, c_vars) -> List[Operation]:
    """Read the recipe from a solved cp.build_quantum_cpsat model."""
    operations = [
        Operation(LC, step, i)
        for step, row in enumerate(LC_vars)
        for i, var in enumerate(row)
        if solver.BooleanValue(var)
    ]
    for kind, variables in ((CZ, CZ_vars), (F, F_vars)):
        operations += [
            Operation(kind, step, i, j)
            for (step, i, j), var in variables.items()
            if solver.BooleanValue(var)
        ]
    operations.sort(key=lambda op: op.step)
    deleted = [i for i, var in enumerate(c_vars) if not solver.BooleanValue(var)]
    return operations + _deletions(operations, deleted)


def operations_from_z3(model, LC_vars, CZ_vars, F_vars, c_vars) -> List[Operation]:
    """Read the recipe from a solved min_sat.build_quantum_maxsat model."""
    import z3  # Only the MaxSAT model needs Z3

    def is_on(var):
        return z3.is_true(model.evaluate(var))

    n_nodes = len(c_vars)
    operations = []
    for step, row in enumerate(LC_vars):
        operations += [Operation(LC, step, i) for i in range(n_nodes) if is_on(row[i])]
        for kind, variables in ((CZ, CZ_vars), (F, F_vars)):
            operations += [
                Operation(kind, step, i, j)
                for i in range(n_nodes)
                for j in range(i + 1, n_nodes)
                if is_on(variables[step][i][j])
            ]
    deleted = [i for i, var in enumerate(c_vars) if not is_on(var)]
    return operations + _deletions(operations, deleted)


def _deletions(operations: List[Operation], nodes: List[int]) -> List[Operation]:
    """Deletions happen together, after the last operation."""
    step = operations[-1].step + 1 if operations else 0
    return [Operation(DELETE, step, node) for node in sorted(nodes)]

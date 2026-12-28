"""Check the CP-SAT model against an exhaustive search on 4- and 6-qubit targets."""

import networkx as nx
import pytest
from ortools.sat.python import cp_model

import cp
from cp_utilities import find_cp_solution

import costs  # cp adds utilities/ and mir_graphs/ to the path
import exact_search
import graph_utilities
import mir_graphs
import recipes

INT_COSTS = {
    "LC": costs.LC_COST_INT,
    "CZ": costs.CZ_COST_INT,
    "F": costs.F_COST_INT,
}

TARGETS = [
    pytest.param(n, *target, id=f"{n}_qubits_{deleted}_deleted_{index}")
    for n, deleted in [(4, 0), (4, 1), (6, 0), (6, 1)]
    for index, target in enumerate(exact_search.get_connected_targets(n, deleted))
]


@pytest.mark.parametrize("n, target, cost, steps", TARGETS)
def test_cp_finds_the_cheapest_recipe(n, target, cost, steps):
    # Fails if a symmetry-breaking constraint removes valid recipes
    initial_graph = graph_utilities.gen_bell_tree(n)
    model, LC, CZ, F, c, p = cp.build_quantum_cpsat(
        N_steps=steps,
        M_nodes=n,
        K_nodes=target.number_of_nodes(),
        initial_edges=set(initial_graph.edges()),
        target_edges=set(target.edges()),
    )

    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 4
    solver.parameters.max_time_in_seconds = 60
    status = solver.Solve(model)

    assert status == cp_model.OPTIMAL, solver.StatusName(status)
    assert round(solver.ObjectiveValue()) == cost

    operations = recipes.operations_from_cpsat(solver, LC, CZ, F, c)
    assert nx.is_isomorphic(recipes.replay(operations, initial_graph), target)


def solve_4_qubits(target):
    return find_cp_solution(
        M_nodes=4,
        K_nodes=4,
        initial_edges=set(graph_utilities.gen_bell_tree(4).edges()),
        target_edges=set(target.edges()),
        max_time=30,
        max_depth=5,
    )


@pytest.mark.parametrize("target, cost, steps", exact_search.get_connected_targets(4))
def test_solution_is_proven_optimal(target, cost, steps):
    solution = solve_4_qubits(target)

    assert solution.cost == cost
    assert solution.proven_optimal


def test_solution_is_not_proven_after_a_timeout(monkeypatch):
    original_solve = cp_model.CpSolver.Solve
    depths = iter(range(1, 6))

    def solve_with_timeout_at_depth_4(solver, model):
        if next(depths) == 4:
            return cp_model.UNKNOWN
        return original_solve(solver, model)

    monkeypatch.setattr(cp_model.CpSolver, "Solve", solve_with_timeout_at_depth_4)
    solution = solve_4_qubits(nx.star_graph(3))

    assert solution.undecided_depths == [4]
    assert not solution.proven_optimal


@pytest.mark.parametrize("n", [4, 6])
def test_stored_recipes_are_not_cheaper_than_the_exact_search(n):
    targets = exact_search.get_connected_targets(n)

    for recipe in mir_graphs.create_recipes_from_json(n):
        operations = recipes.parse_recipe(recipe)
        graph = recipes.replay(operations, graph_utilities.gen_bell_tree(n))

        cost = next(c for target, c, _ in targets if nx.is_isomorphic(target, graph))
        assert cost <= sum(INT_COSTS[op.kind] for op in operations)

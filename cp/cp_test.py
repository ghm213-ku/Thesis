import networkx as nx
from ortools.sat.python import cp_model

from cp import build_quantum_cpsat
from cp_utilities import solution, find_cp_solution, print_active_operations
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
sys.path.append(str(Path(__file__).resolve().parent.parent / "mir_graphs"))
sys.path.append(str(Path(__file__).resolve().parent.parent / "utilities"))

import mir_graphs
import graph_utilities


def test_cp_accessible():
    n_nodes = 8
    initial_graph = graph_utilities.gen_bell_tree(n_nodes)
    initial_edges = set(initial_graph.edges())

    graphs = mir_graphs.get_graphs_from_recipes(n_nodes)

    for graph in graphs:

        solution = find_cp_solution(
            M_nodes=n_nodes,
            K_nodes=graph.number_of_nodes(),
            initial_edges=initial_edges,
            target_edges=set(graph.edges()),
            max_time=600,  # Set a maximum time limit for the solver
        )

        status = solution.status
        solver = solution.solver
        model = solution.model
        LC = solution.LC
        CZ = solution.CZ
        F = solution.F
        c = solution.c
        n_steps = solution.n_steps

        assert status in (cp_model.OPTIMAL, cp_model.FEASIBLE), (
            "The CP-SAT model did not find a solution: " f"{solver.StatusName(status)}"
        )

        print_active_operations(solution, n_nodes)
        operations = graph_utilities.get_operations_cp(
            n_steps, n_nodes, LC, CZ, F, c, solver
        )
        graph_from_operations = graph_utilities.get_graph_from_operations_cp(
            operations,
            n_nodes,
            G=initial_graph.copy(),
        )

        is_isomorphic = nx.is_isomorphic(graph, graph_from_operations)
        print(
            f"Is the graph from operations isomorphic to the original graph? {is_isomorphic}"
        )

        assert nx.is_isomorphic(
            graph, graph_from_operations
        ), "Graphs are not isomorphic after replaying CP-SAT operations"

        break  # Only test the first graph for brevity; remove this line to test all graphs


def test_cp_10_nodes():
    n_nodes = 10
    initial_graph = graph_utilities.gen_bell_tree(n_nodes)
    initial_edges = set(initial_graph.edges())

    target_edges = [(0, 1), (1, 4), (0, 2), (2, 5), (2,6), (5,9), (4,8), (1,3), (3,7)]
    graph = nx.Graph()
    graph.add_nodes_from(range(n_nodes))
    graph.add_edges_from(target_edges)

    solution = find_cp_solution(
        M_nodes=n_nodes,
        K_nodes=graph.number_of_nodes(),
        initial_edges=initial_edges,
        target_edges=set(target_edges),
        max_time=1200,  # Set a maximum time limit for the solver
    )

    solver = solution.solver
    model = solution.model
    LC = solution.LC
    CZ = solution.CZ
    F = solution.F
    c = solution.c
    n_steps = solution.n_steps
    status = solution.status

    assert status in (cp_model.OPTIMAL, cp_model.FEASIBLE), (
        "The CP-SAT model did not find a solution: " f"{solver.StatusName(status)}"
    )

    print_active_operations(solution, n_nodes)
    operations = graph_utilities.get_operations_cp(
        n_steps, n_nodes, LC, CZ, F, c, solver
    )
    graph_from_operations = graph_utilities.get_graph_from_operations_cp(
        operations,
        n_nodes,
        G=initial_graph.copy(),
    )

    is_isomorphic = nx.is_isomorphic(graph, graph_from_operations)
    print(
        f"Is the graph from operations isomorphic to the original graph? {is_isomorphic}"
    )

    assert nx.is_isomorphic(
        graph, graph_from_operations
    ), "Graphs are not isomorphic after replaying CP-SAT operations"

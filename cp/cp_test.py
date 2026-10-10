import networkx as nx
from ortools.sat.python import cp_model

from cp import build_quantum_cpsat
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
sys.path.append(str(Path(__file__).resolve().parent.parent / "mir_graphs"))
sys.path.append(str(Path(__file__).resolve().parent.parent / "utilities"))

import mir_graphs
import graph_utilities


class solution:
    def __init__(self, solver, model, LC, CZ, F, c, n_steps):
        self.solver = solver
        self.model = model
        self.LC = LC
        self.CZ = CZ
        self.F = F
        self.c = c
        self.n_steps = n_steps


def find_cp_solution(M_nodes, K_nodes, initial_edges, target_edges):
    best_cost = 999999  # Start with an infinite budget

    best_solution = None  # To store the best solution found

    for N in range(4, 16):
        print(f"\n--- Searching at Depth N={N} with Budget <= {best_cost - 1} ---")

        # Build your model using the function from earlier
        model, dummy, LC, CZ, F, c, p = build_quantum_cpsat(
            N_steps=N,
            M_nodes=M_nodes,
            K_nodes=K_nodes,
            initial_edges=initial_edges,
            target_edges=target_edges,
            parity_rule="same",
        )

        # Re-declare the cost function exactly as before
        cost_terms = []
        for n in range(N):
            for i in range(M_nodes):
                cost_terms.append(1 * LC[n][i])
                for j in range(i + 1, M_nodes):
                    if (n, i, j) in CZ:
                        cost_terms.append(317 * CZ[n, i, j])
                for j in range(M_nodes):
                    if (n, i, j) in F:
                        cost_terms.append(100 * F[n, i, j])

        total_cost = sum(cost_terms)

        # THE MAGIC TRICK: Force the solver to beat the previous best score
        if best_cost < 999999:
            model.Add(total_cost <= best_cost - 1)

        model.Minimize(total_cost)

        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 8
        solver.parameters.max_time_in_seconds = 120.0

        status = solver.Solve(model)

        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            current_cost = int(solver.ObjectiveValue())
            print(f"Success! Found cheaper sequence at depth {N}. Cost: {current_cost}")

            # Save the new budget and sequence
            best_cost = current_cost
            best_solution = solution(solver, model, LC, CZ, F, c, N)
        elif status == cp_model.INFEASIBLE:
            print(f"Model is infeasible at depth {N}. Continuing search...")
            if best_cost < 999999:
                return best_solution  # Return the best solution found so far
        else:  # cp_model.UNKNOWN (Timeout)
            print(f"Timeout or unknown status at depth {N}. Continuing search...")
            if best_cost < 999999:
                return best_solution  # Return the best solution found so far
    return best_solution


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
        )

        solver = solution.solver
        model = solution.model
        LC = solution.LC
        CZ = solution.CZ
        F = solution.F
        c = solution.c
        n_steps = solution.n_steps

        status = solver.Solve(model)

        assert status in (cp_model.OPTIMAL, cp_model.FEASIBLE), (
            "The CP-SAT model did not find a solution: " f"{solver.StatusName(status)}"
        )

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

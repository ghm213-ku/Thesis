import cp
from ortools.sat.python import cp_model

import recipes  # cp adds utilities/ to the path


class solution:
    """The cheapest recipe found, with the solver state needed to read it.

    status is the solver status at depth n_steps only. For the whole search:
    undecided_depths lists the depths that ran out of time, and proven_optimal
    is True if there are none, so no recipe of up to max_depth steps is cheaper.
    """

    def __init__(self, status, solver, model, LC, CZ, F, c, n_steps):
        self.status = status
        self.solver = solver
        self.model = model
        self.LC = LC
        self.CZ = CZ
        self.F = F
        self.c = c
        self.n_steps = n_steps
        self.cost = round(solver.ObjectiveValue())
        self.undecided_depths = []

    @property
    def proven_optimal(self):
        return not self.undecided_depths

    def operations(self):
        return recipes.operations_from_cpsat(
            self.solver, self.LC, self.CZ, self.F, self.c
        )


def find_cp_solution(
    M_nodes, K_nodes, initial_edges, target_edges, max_time=120, max_depth=11
):
    """Find the cheapest recipe with 1 to max_depth steps.

    max_time is the limit in seconds for each depth. Returns a solution, or None
    if no depth gave one. Check solution.proven_optimal before calling the result
    optimal.
    """
    best_cost = 999999  # Start with an infinite budget

    best_solution = None  # To store the best solution found
    undecided_depths = []  # Depths that ended without a proof

    for N in range(1, max_depth + 1):
        print(f"\n--- Searching at Depth N={N} with Budget <= {best_cost - 1} ---")

        # Build your model using the function from earlier
        model, LC, CZ, F, c, p = cp.build_quantum_cpsat(
            N_steps=N,
            M_nodes=M_nodes,
            K_nodes=K_nodes,
            initial_edges=initial_edges,
            target_edges=target_edges,
            parity_rule="same",
        )

        total_cost = cp.recipe_cost(LC, CZ, F)

        # THE MAGIC TRICK: Force the solver to beat the previous best score
        if best_cost < 999999:
            model.Add(total_cost <= best_cost - 1)

        model.Minimize(total_cost)

        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 8
        solver.parameters.max_time_in_seconds = max_time

        status = solver.Solve(model)

        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            current_cost = round(solver.ObjectiveValue())
            print(f"Success! Found cheaper sequence at depth {N}. Cost: {current_cost}")

            # Save the new budget and sequence
            best_cost = current_cost
            best_solution = solution(status, solver, model, LC, CZ, F, c, N)
        elif status == cp_model.INFEASIBLE:
            print(f"No cheaper sequence at depth {N}. Continuing search...")
        else:  # cp_model.UNKNOWN (Timeout)
            print(f"Timeout or unknown status at depth {N}. Continuing search...")

        if status not in (cp_model.OPTIMAL, cp_model.INFEASIBLE):
            undecided_depths.append(N)

    if best_solution is None:
        print(f"\nNo sequence found with up to {max_depth} steps.")
    else:
        best_solution.undecided_depths = undecided_depths
        print(f"\nBest cost: {best_cost}, at depth {best_solution.n_steps}.")
    if undecided_depths:
        print(f"Not proven: depths {undecided_depths} ran out of time.")
    else:
        print(f"Proven for every depth up to {max_depth}.")
    return best_solution


def print_active_operations(solution):
    print("--- Active Operations ---")
    for op in solution.operations():
        print(f"Step {op.step}: {op}")

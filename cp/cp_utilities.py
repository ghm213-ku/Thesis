import cp

class solution:
    def __init__(self, status, solver, model, dummy, LC, CZ, F, c, n_steps):
        self.status = status
        self.solver = solver
        self.model = model
        self.dummy = dummy
        self.LC = LC
        self.CZ = CZ
        self.F = F
        self.c = c
        self.n_steps = n_steps


def find_cp_solution(M_nodes, K_nodes, initial_edges, target_edges, max_time=120):
    best_cost = 999999  # Start with an infinite budget

    best_solution = None  # To store the best solution found

    for N in range(4, 16):
        print(f"\n--- Searching at Depth N={N} with Budget <= {best_cost - 1} ---")

        # Build your model using the function from earlier
        model, dummy, LC, CZ, F, c, p = cp.build_quantum_cpsat(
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
        solver.parameters.max_time_in_seconds = max_time

        status = solver.Solve(model)

        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            current_cost = int(solver.ObjectiveValue())
            print(f"Success! Found cheaper sequence at depth {N}. Cost: {current_cost}")

            # Save the new budget and sequence
            best_cost = current_cost
            best_solution = solution(status, solver, model, dummy, LC, CZ, F, c, N)
        elif status == cp_model.INFEASIBLE:
            print(f"Model is infeasible at depth {N}. Continuing search...")
            if best_cost < 999999:
                # return best_solution  # Return the best solution found so far
                pass
        else:  # cp_model.UNKNOWN (Timeout)
            print(f"Timeout or unknown status at depth {N}. Continuing search...")
            if best_cost < 999999:
                # return best_solution  # Return the best solution found so far
                pass
    return best_solution


def print_active_operations(solution, n_nodes):
    print("--- Active Operations ---")
    for step in range(solution.n_steps):
        if solution.solver.BooleanValue(solution.dummy[step]):
            print(f"Step {step}: [Dummy / Wait]")
            continue

        for node in range(n_nodes):
            if solution.solver.BooleanValue(solution.LC[step][node]):
                print(f"Step {step}: LC on physical node {node}")
                break

        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                if (step, i, j) in solution.CZ and solution.solver.BooleanValue(
                    solution.CZ[step, i, j]
                ):
                    print(f"Step {step}: CZ between {i} and {j}")
                    break

        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                if (step, i, j) in solution.F and solution.solver.BooleanValue(
                    solution.F[step, i, j]
                ):
                    print(f"Step {step}: Fusion({i} <- {j})")
                    break
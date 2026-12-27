from ortools.sat.python import cp_model
from collections import defaultdict
import time

import sys
from pathlib import Path
import networkx as nx

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
sys.path.append(str(Path(__file__).resolve().parent.parent / "mir_graphs"))
sys.path.append(str(Path(__file__).resolve().parent.parent / "utilities"))

import mir_graphs
import graph_utilities


def build_quantum_cpsat(
    N_steps: int,
    M_nodes: int,
    K_nodes: int,
    initial_edges: set,
    target_edges: set,
    parity_rule: str = "same",  # "same" (i % 2 == j % 2) or "different" (i % 2 != j % 2)
):
    model = cp_model.CpModel()

    # --- 1. Variable Declarations ---
    LC = [
        [model.NewBoolVar(f"LC_{n}_{i}") for i in range(M_nodes)]
        for n in range(N_steps)
    ]

    CZ = {}
    for n in range(N_steps):
        for i in range(M_nodes):
            for j in range(i + 1, M_nodes):
                CZ[n, i, j] = model.NewBoolVar(f"CZ_{n}_{i}_{j}")

    F = {}
    for n in range(N_steps):
        for i in range(M_nodes):
            for j in range(i + 1, M_nodes):
                F[n, i, j] = model.NewBoolVar(f"F_{n}_{i}_{j}")

    # E-matrix: undirected edges, defined only for i < j
    E = {}
    for n in range(N_steps + 1):
        for i in range(M_nodes):
            for j in range(i + 1, M_nodes):
                E[n, i, j] = model.NewBoolVar(f"E_{n}_{i}_{j}")

    def get_E(n, u, v):
        if u == v:
            return None
        return E[n, min(u, v), max(u, v)]

    # L-matrix: leaders
    L = {}
    for n in range(N_steps + 1):
        for i in range(M_nodes):
            for j in range(M_nodes):
                L[n, i, j] = model.NewBoolVar(f"L_{n}_{i}_{j}")

    # Isomorphism variables
    c = [model.NewBoolVar(f"c_{i}") for i in range(M_nodes)]
    p = [
        [model.NewBoolVar(f"p_{i}_{j}") for j in range(K_nodes)] for i in range(M_nodes)
    ]
    M_mat = {}
    for i in range(M_nodes):
        for j in range(i + 1, M_nodes):
            M_mat[i, j] = model.NewBoolVar(f"M_{i}_{j}")

    def get_M(u, v):
        if u == v:
            return None
        return M_mat[min(u, v), max(u, v)]

    # --- 2. Initial State Boundary Conditions (n = 0) ---
    for i in range(M_nodes):
        for j in range(i + 1, M_nodes):
            if (i, j) in initial_edges or (j, i) in initial_edges:
                model.Add(E[0, i, j] == 1)
            else:
                model.Add(E[0, i, j] == 0)

    # Pin initial leaders to min(u, v) for each Bell pair to break root symmetry
    for x in range(M_nodes):
        for y in range(M_nodes):
            is_match = False
            for u, v in initial_edges:
                leader = min(u, v)
                if x == leader and y in (u, v):
                    is_match = True
                    break
            model.Add(L[0, x, y] == (1 if is_match else 0))

    # Constraint : Maximum M/2 - 1 two-qubit operations globally
    max_2q_gates = (M_nodes // 2) - 1

    all_cz = [
        CZ[n, i, j]
        for n in range(N_steps)
        for i in range(M_nodes)
        for j in range(i + 1, M_nodes)
        if (n, i, j) in CZ
    ]
    all_f = [
        F[n, i, j]
        for n in range(N_steps)
        for i in range(M_nodes)
        for j in range(i + 1, M_nodes)
        if (n, i, j) in F
    ]

    model.Add(sum(all_cz) + sum(all_f) <= max_2q_gates)

    # Constraint : LC restriction applies ONLY after CZ gates
    AllowedLC = [
        [model.NewBoolVar(f"AllowedLC_{n}_{i}") for i in range(M_nodes)]
        for n in range(N_steps)
    ]

    # At step 0, all nodes are allowed
    for i in range(M_nodes):
        model.Add(AllowedLC[0][i] == 1)

    for n in range(N_steps - 1):
        # 1. Did a CZ gate fire at step n?
        cz_at_n = [
            CZ[n, i, j]
            for i in range(M_nodes)
            for j in range(i + 1, M_nodes)
            if (n, i, j) in CZ
        ]
        is_cz_n = model.NewBoolVar(f"is_cz_{n}")
        model.Add(is_cz_n == sum(cz_at_n))

        # 2. Did a Fusion gate fire at step n?
        f_at_n = [
            F[n, i, j]
            for i in range(M_nodes)
            for j in range(i + 1, M_nodes)
            if (n, i, j) in F
        ]
        is_f_n = model.NewBoolVar(f"is_f_{n}")
        model.Add(is_f_n == sum(f_at_n))

        for k in range(M_nodes):
            # Check if node k is an operand in the active CZ gate
            k_in_cz = sum(
                CZ[n, i, j]
                for i in range(M_nodes)
                for j in range(i + 1, M_nodes)
                if (n, i, j) in CZ and k in (i, j)
            )

            # Case A: If CZ fires, restrict AllowedLC at step n+1 strictly to {i, j}
            model.Add(AllowedLC[n + 1][k] == k_in_cz).OnlyEnforceIf(is_cz_n)

            # Case B: If Fusion fires, reset AllowedLC so all nodes are valid
            model.Add(AllowedLC[n + 1][k] == 1).OnlyEnforceIf(is_f_n)

            # Case C: If LC or Dummy fires, carry over the previous allowed state
            model.Add(AllowedLC[n + 1][k] == AllowedLC[n][k]).OnlyEnforceIf(
                [is_cz_n.Not(), is_f_n.Not()]
            )

    # Enforce that an LC can only fire on node i if AllowedLC is true
    for n in range(N_steps):
        for i in range(M_nodes):
            model.AddImplication(LC[n][i], AllowedLC[n][i])

    # --- 3. Step Constraints (0 to N-1) ---
    for n in range(N_steps):
        # 3.1 Parity restriction & Operation Exclusivity
        valid_ops = [LC[n][i] for i in range(M_nodes)]

        for i in range(M_nodes):
            for j in range(i + 1, M_nodes):
                is_valid_parity = (
                    (i % 2 == j % 2) if parity_rule == "same" else (i % 2 != j % 2)
                )
                if is_valid_parity:
                    valid_ops.append(CZ[n, i, j])
                else:
                    model.Add(CZ[n, i, j] == 0)

        for i in range(M_nodes):
            for j in range(i + 1, M_nodes):
                if i != j:
                    is_valid_parity = (
                        (i % 2 == j % 2) if parity_rule == "same" else (i % 2 != j % 2)
                    )
                    if is_valid_parity:
                        valid_ops.append(F[n, i, j])
                    else:
                        model.Add(F[n, i, j] == 0)

        model.AddExactlyOne(valid_ops)

        # 3.3 Leader Consistency at step n
        for j in range(M_nodes):
            model.AddExactlyOne([L[n, i, j] for i in range(M_nodes)])
            for i in range(M_nodes):
                model.AddImplication(L[n, i, j], L[n, i, i])

        for y in range(M_nodes):
            for z in range(y + 1, M_nodes):
                for x in range(M_nodes):
                    model.Add(L[n, x, y] == L[n, x, z]).OnlyEnforceIf(E[n, y, z])

        # CZ and F require operands from different components
        for i in range(M_nodes):
            for j in range(i + 1, M_nodes):
                if (n, i, j) in CZ:
                    for x in range(M_nodes):
                        model.Add(L[n, x, i] + L[n, x, j] <= 1).OnlyEnforceIf(
                            CZ[n, i, j]
                        )

        for i in range(M_nodes):
            for j in range(i + 1, M_nodes):
                if (n, i, j) in F:
                    for x in range(M_nodes):
                        model.Add(L[n, x, i] + L[n, x, j] <= 1).OnlyEnforceIf(
                            F[n, i, j]
                        )

        # Leader count drops by 1 on CZ or F
        active_gate = model.NewBoolVar(f"active_gate_{n}")
        gate_terms = [
            CZ[n, i, j]
            for i in range(M_nodes)
            for j in range(i + 1, M_nodes)
            if (n, i, j) in CZ
        ] + [
            F[n, i, j]
            for i in range(M_nodes)
            for j in range(i + 1, M_nodes)
            if (n, i, j) in F
        ]
        model.Add(active_gate == sum(gate_terms))
        model.Add(
            sum(L[n, x, x] for x in range(M_nodes))
            - sum(L[n + 1, x, x] for x in range(M_nodes))
            == active_gate
        )

        # 3.4 Local Complementation (LC)
        for i in range(M_nodes):
            for k in range(M_nodes):
                if k != i:
                    model.Add(get_E(n + 1, i, k) == get_E(n, i, k)).OnlyEnforceIf(
                        LC[n][i]
                    )

            for j1 in range(M_nodes):
                for j2 in range(j1 + 1, M_nodes):
                    if i != j1 and i != j2:
                        prod = model.NewBoolVar(f"lc_prod_{n}_{i}_{j1}_{j2}")
                        model.AddBoolAnd(
                            [get_E(n, i, j1), get_E(n, i, j2)]
                        ).OnlyEnforceIf(prod)
                        model.AddBoolOr(
                            [get_E(n, i, j1).Not(), get_E(n, i, j2).Not()]
                        ).OnlyEnforceIf(prod.Not())

                        model.Add(
                            get_E(n + 1, j1, j2) != get_E(n, j1, j2)
                        ).OnlyEnforceIf([LC[n][i], prod])
                        model.Add(
                            get_E(n + 1, j1, j2) == get_E(n, j1, j2)
                        ).OnlyEnforceIf([LC[n][i], prod.Not()])

            for x in range(M_nodes):
                for y in range(M_nodes):
                    model.Add(L[n + 1, x, y] == L[n, x, y]).OnlyEnforceIf(LC[n][i])

        # 3.5 CZ Operations
        for i in range(M_nodes):
            for j in range(i + 1, M_nodes):
                if (n, i, j) in CZ:
                    model.Add(get_E(n + 1, i, j) == 1).OnlyEnforceIf(CZ[n, i, j])
                    for a in range(M_nodes):
                        for b in range(a + 1, M_nodes):
                            if (a, b) != (i, j):
                                model.Add(
                                    get_E(n + 1, a, b) == get_E(n, a, b)
                                ).OnlyEnforceIf(CZ[n, i, j])

        # 3.6 Fusion Operations
        for i in range(M_nodes):
            for j in range(i + 1, M_nodes):
                if (n, i, j) in F:
                    model.Add(get_E(n + 1, i, j) == 1).OnlyEnforceIf(F[n, i, j])

                    for k in range(M_nodes):
                        if k != i and k != j:
                            model.Add(get_E(n + 1, j, k) == 0).OnlyEnforceIf(F[n, i, j])
                            model.AddBoolOr(
                                [get_E(n, i, k), get_E(n, j, k)]
                            ).OnlyEnforceIf([F[n, i, j], get_E(n + 1, i, k)])
                            model.Add(get_E(n + 1, i, k) == 1).OnlyEnforceIf(
                                [F[n, i, j], get_E(n, i, k)]
                            )
                            model.Add(get_E(n + 1, i, k) == 1).OnlyEnforceIf(
                                [F[n, i, j], get_E(n, j, k)]
                            )
                            model.Add(get_E(n + 1, i, k) == 0).OnlyEnforceIf(
                                [F[n, i, j], get_E(n, i, k).Not(), get_E(n, j, k).Not()]
                            )

                    for a in range(M_nodes):
                        for b in range(a + 1, M_nodes):
                            if a not in (i, j) and b not in (i, j):
                                model.Add(
                                    get_E(n + 1, a, b) == get_E(n, a, b)
                                ).OnlyEnforceIf(F[n, i, j])

        # 3.7 Symmetry Breaking Cuts
        if n < N_steps - 1:
            for i in range(M_nodes):
                model.Add(LC[n][i] + LC[n + 1][i] <= 1)

    # --- 4. Subgraph Isomorphism & Vertex Deletion ---
    for i in range(M_nodes):
        for j in range(i + 1, M_nodes):
            model.AddBoolAnd([E[N_steps, i, j], c[i], c[j]]).OnlyEnforceIf(M_mat[i, j])
            model.AddBoolOr(
                [E[N_steps, i, j].Not(), c[i].Not(), c[j].Not()]
            ).OnlyEnforceIf(M_mat[i, j].Not())

    # Target cardinality preservation
    model.Add(sum(c) == K_nodes)
    model.Add(
        sum(M_mat[i, j] for i in range(M_nodes) for j in range(i + 1, M_nodes))
        == len(target_edges)
    )

    for j in range(K_nodes):
        model.AddExactlyOne([p[i][j] for i in range(M_nodes)])

    for i in range(M_nodes):
        model.Add(sum(p[i][j] for j in range(K_nodes)) == c[i])

    # Degree preservation cuts
    target_degrees = defaultdict(int)
    for u, v in target_edges:
        target_degrees[u] += 1
        target_degrees[v] += 1

    for i in range(M_nodes):
        deg_i = sum(get_M(i, k) for k in range(M_nodes) if k != i)
        target_deg_sum = sum(target_degrees[j] * p[i][j] for j in range(K_nodes))
        model.Add(deg_i == target_deg_sum)

    # Structural adjacency mapping
    for i in range(M_nodes):
        for k in range(M_nodes):
            if i != k:
                for j in range(K_nodes):
                    Z = model.NewBoolVar(f"Z_{i}_{k}_{j}")
                    model.AddBoolAnd([get_M(i, k), p[k][j]]).OnlyEnforceIf(Z)
                    model.AddBoolOr([get_M(i, k).Not(), p[k][j].Not()]).OnlyEnforceIf(
                        Z.Not()
                    )

    for i in range(M_nodes):
        for j in range(K_nodes):
            lhs = sum(
                model.NewBoolVar(f"Z_tmp_{i}_{k}_{j}") for k in range(M_nodes) if k != i
            )
            # Recompute direct Z terms for cleaner expression
            z_terms = []
            for k in range(M_nodes):
                if k != i:
                    z_var = model.NewBoolVar(f"Z_iso_{i}_{k}_{j}")
                    model.AddBoolAnd([get_M(i, k), p[k][j]]).OnlyEnforceIf(z_var)
                    model.AddBoolOr([get_M(i, k).Not(), p[k][j].Not()]).OnlyEnforceIf(
                        z_var.Not()
                    )
                    z_terms.append(z_var)

            rhs = sum(
                p[i][l]
                for l in range(K_nodes)
                if l != j
                and (
                    (min(l, j), max(l, j)) in target_edges
                    or (max(l, j), min(l, j)) in target_edges
                )
            )
            model.Add(sum(z_terms) == rhs)

    # --- Advanced Symmetry & Operation Sequencing Constraints ---

    # 1. First Gate MUST be a Two-Qubit Gate (CZ or F)
    cz_0 = [
        CZ[0, i, j]
        for i in range(M_nodes)
        for j in range(i + 1, M_nodes)
        if (0, i, j) in CZ
    ]
    f_0 = [
        F[0, i, j]
        for i in range(M_nodes)
        for j in range(i + 1, M_nodes)
        if (0, i, j) in F
    ]
    model.Add(sum(cz_0) + sum(f_0) == 1)

    # 2. Tail Phase Tracker (T[n] == 1 if NO future 2Q gates exist from step n onwards)
    T = [model.NewBoolVar(f"T_{n}") for n in range(N_steps)]
    for n in range(N_steps):
        future_2q = []
        for m in range(n, N_steps):
            future_2q.extend(
                [
                    CZ[m, i, j]
                    for i in range(M_nodes)
                    for j in range(i + 1, M_nodes)
                    if (m, i, j) in CZ
                ]
            )
            future_2q.extend(
                [
                    F[m, i, j]
                    for i in range(M_nodes)
                    for j in range(i + 1, M_nodes)
                    if (m, i, j) in F
                ]
            )

        # Link T[n] to the sum of future 2Q gates
        model.Add(sum(future_2q) == 0).OnlyEnforceIf(T[n])
        model.Add(sum(future_2q) > 0).OnlyEnforceIf(T[n].Not())

    # 3. Dynamic LC Precondition Rules
    for n in range(1, N_steps):
        # We only enforce strict topological rules if we are NOT in the final LC tail phase
        enforce = T[n].Not()

        for k in range(M_nodes):

            # Rule A: Post-CZ Restriction
            for i in range(M_nodes):
                for j in range(i + 1, M_nodes):
                    if (n - 1, i, j) in CZ and k not in (i, j):
                        # If CZ(i,j) fired at n-1, LC(k) is forbidden unless it's i or j
                        model.Add(LC[n][k] == 0).OnlyEnforceIf(
                            [enforce, CZ[n - 1, i, j]]
                        )

            # Rule B: Post-Fusion Restriction
            for i in range(M_nodes):
                for j in range(i + 1, M_nodes):
                    if (n - 1, i, j) in F and k not in (i, j):
                        # If F(i,j) fired at n-1, LC(k) requires edge (j, k) to have existed at n-1
                        model.Add(
                            LC[n][k] <= get_E(n - 1, j, k) + get_E(n - 1, i, k)
                        ).OnlyEnforceIf([enforce, F[n - 1, i, j]])

            # Rule C: Commutativity-Based LC Sorting
            for x in range(M_nodes):
                for y in range(M_nodes):
                    if x == y:
                        # Prevent consecutive self-inverses globally
                        model.Add(LC[n][y] == 0).OnlyEnforceIf(LC[n - 1][x])

                    elif x > y:
                        # If the solver tries to apply LCs in descending order (x > y),
                        # this is ONLY legal if they DO NOT commute.
                        # They do not commute if and only if they share an edge.
                        # Therefore, if x > y, we force the edge to equal 1.
                        # If the edge is 0, this order is blocked, forcing the canonical x < y order.
                        model.Add(get_E(n - 1, x, y) == 1).OnlyEnforceIf(
                            [enforce, LC[n - 1][x], LC[n][y]]
                        )

    # --- Component Merging Symmetry Breaker (Directed Union-Find) ---

    for n in range(1, N_steps):
        for i in range(M_nodes):
            for j in range(i + 1, M_nodes):

                gate_vars = []
                if (n - 1, i, j) in CZ:
                    gate_vars.append(CZ[n - 1, i, j])
                if (n - 1, i, j) in F:
                    gate_vars.append(F[n - 1, i, j])

                if gate_vars:
                    gate_fired = model.NewBoolVar(f"2q_fired_{n-1}_{i}_{j}")
                    model.AddBoolOr(gate_vars).OnlyEnforceIf(gate_fired)
                    model.AddBoolAnd([v.Not() for v in gate_vars]).OnlyEnforceIf(
                        gate_fired.Not()
                    )

                    for x in range(M_nodes):
                        # FIX: Using tuple indexing L[n, x, i] instead of nested lists
                        # (If your dict is keyed as L[n, i, x], swap the indices here)
                        model.Add(L[n, x, i] == L[n - 1, x, i]).OnlyEnforceIf(
                            gate_fired
                        )
                        model.Add(L[n, x, j] == L[n - 1, x, i]).OnlyEnforceIf(
                            gate_fired
                        )
    # --- Disjoint 2-Qubit Gate Symmetry Breaker ---
    # Enforces lexicographical sorting (i < x) for ANY disjoint 2Q gates

    # --- 2-Qubit Gate Symmetry Breaker (Disjoint & Shared-Control) ---

    for n in range(N_steps - 1):
        for i in range(M_nodes):
            for j in range(i + 1, M_nodes):

                vars_n = []
                if (n, i, j) in CZ:
                    vars_n.append(CZ[n, i, j])
                if (n, i, j) in F:
                    vars_n.append(F[n, i, j])
                if not vars_n:
                    continue

                gate_n_fired = model.NewBoolVar(f"2q_fired_{n}_{i}_{j}")
                model.AddBoolOr(vars_n).OnlyEnforceIf(gate_n_fired)
                model.AddBoolAnd([v.Not() for v in vars_n]).OnlyEnforceIf(
                    gate_n_fired.Not()
                )

                for x in range(M_nodes):
                    for y in range(x + 1, M_nodes):

                        # 1. Do these two gates commute?
                        is_disjoint = x not in (i, j) and y not in (i, j)
                        shares_same_control = (
                            x == i
                        )  # They share exactly the first node

                        if is_disjoint or shares_same_control:

                            # 2. Since they commute, we enforce a strict canonical order: (i, j) < (x, y)
                            # If the solver attempts the reverse order, or tries to do the exact same gate twice, we block it.
                            is_wrong_order = (x < i) or (x == i and y <= j)

                            if is_wrong_order:
                                vars_next = []
                                if (n + 1, x, y) in CZ:
                                    vars_next.append(CZ[n + 1, x, y])
                                if (n + 1, x, y) in F:
                                    vars_next.append(F[n + 1, x, y])

                                for v_next in vars_next:
                                    model.Add(v_next == 0).OnlyEnforceIf(gate_n_fired)

    # --- 5. Objective Function ---
    cost_terms = []
    for n in range(N_steps):
        for i in range(M_nodes):
            cost_terms.append(1 * LC[n][i])
            for j in range(i + 1, M_nodes):
                if (n, i, j) in CZ:
                    cost_terms.append(317 * CZ[n, i, j])
            for j in range(i + 1, M_nodes):
                if (n, i, j) in F:
                    cost_terms.append(100 * F[n, i, j])

    model.Minimize(sum(cost_terms))

    return model, LC, CZ, F, c, p


# --- Execution and Output ---
if __name__ == "__main__":
    # Imported here because cp_utilities itself imports this module
    from cp_utilities import find_cp_solution, print_active_operations

    n_nodes = 10
    initial_graph = graph_utilities.gen_bell_tree(n_nodes)
    initial_edges = set(initial_graph.edges())

    target_edges = [
        (0, 1),
        (0, 2),
        (1, 3),
        (1, 4),
        (2, 5),
        (2, 6),
        (3, 7),
        (4, 8),
        (5, 9),
    ]
    graph = nx.Graph()
    graph.add_nodes_from(range(n_nodes))
    graph.add_edges_from(target_edges)

    solution = find_cp_solution(
        M_nodes=n_nodes,
        K_nodes=10,
        initial_edges=initial_edges,
        target_edges=set(target_edges),
        max_time=36000,  # Set a maximum time limit for the solver
    )

    if solution is None:
        sys.exit("No solution found within the time limit.")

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

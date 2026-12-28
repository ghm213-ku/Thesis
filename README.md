# Graph-state synthesis from Bell pairs

This repo finds cheap sequences of operations ("recipes") that turn a set of Bell pairs into a target graph state. The same problem is modelled in several ways (ILP, CP-SAT, MaxSAT, a Benders-style decomposition and exhaustive search) so the approaches can be compared.

## The problem

The starting state for `n` qubits (`n` even) is the set of Bell pairs `(0,1), (2,3), …`. Each step applies one operation:

| Operation | Effect on the graph | Cost in the ILP |
|---|---|---|
| `LC(i)` | Local complement: flips all edges between neighbours of `i` | 0.01 |
| `CZ(i,j)` | Toggles the edge `i–j` | 3.17 (≈ −log₂ 1/9) |
| `F(i,j)` / `FUSION(i,j)` | Moves `j`'s neighbours to `i` and leaves `j` attached to `i` | 1.0 (= −log₂ 1/2) |

Minimising the cost therefore maximises the success probability, with local complements as a tie-breaker. In the ILP and CP-SAT models, CZ and fusion only act between qubits of the same parity that are in different connected components. Qubits can also be deleted at the end, so the target may be smaller than `n`.

## Setup

The code has been run with Python 3.10 on macOS.

```bash
python3.10 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

**Gurobi:** the ILP and decomposition code need [Gurobi](https://www.gurobi.com/). The licence bundled with `gurobipy` only covers very small models (roughly 4 qubits). Anything larger needs a full licence, which is free for academic use.

**SageMath:** only `Rank-width/` needs it. It needs a full SageMath installation; the `sagemath` package on PyPI does not provide `sage.all`.

**graphstate-opt (optional):** only `find_mer` and `delete_graphs_under_LC` in `utilities/graph_utilities.py` need it. Install it with `pip install graphstate-opt`.

## Quick check

This solves the 4-qubit benchmark instances in a few seconds and checks each recipe by replaying it. It writes to `/tmp`, so the stored results are left alone.

```bash
python benchmark/run_benchmarks.py run --sizes 4 --time-limit 60 --out /tmp/thesis_check.csv
```

Each instance should end with `OPTIMAL … replay=True`. To check CP-SAT, which needs no Gurobi licence:

```bash
python benchmark/run_benchmarks.py run --backend cpsat --phases reachable,deletion_iso --sizes 4,6 --time-limit 60 --out /tmp/thesis_check_cp.csv
```

## Solving your own target

Run these snippets from the repo root.

### ILP (Gurobi)

Use `ILP/ilp_latest.py`; `ilp.py` and `ilp_copy.py` are earlier versions.

```python
import sys
sys.path[:0] = ["ILP", "utilities"]

import networkx as nx
import pulp
import graph_utilities as gu
import recipes
from ilp_latest import ILPModel

n = 4
target = nx.Graph()
target.add_nodes_from(range(n))  # add nodes in order: the matrix follows node order
target.add_edges_from([(0, 1), (0, 2), (0, 3)])

prob = ILPModel(
    N=2,      # highest step index, so N + 1 steps
    M=n - 1,  # highest qubit index
    E_0=gu.get_adjacency_matrix(gu.gen_bell_tree(n)),
    L_0=gu.get_leader_matrix(n),
    T=gu.get_adjacency_matrix(target),
).build(isomorphism=True)

prob.solve(pulp.GUROBI(msg=0))
print(pulp.LpStatus[prob.status], pulp.value(prob.objective))

recipe = recipes.operations_from_ilp(prob)
print(recipes.format_recipe(recipe))
result = recipes.replay(recipe, gu.gen_bell_tree(n))  # the graph it produces
```

`isomorphism=True` accepts any relabelling of the target and allows qubit deletion. `isomorphism=False` requires the exact labelled graph and is usually much faster. Unused steps are filled with dummy operations, so `N` can be larger than needed.

### CP-SAT (OR-Tools)

```python
import sys
sys.path[:0] = ["cp", "utilities"]

import graph_utilities as gu
from cp_utilities import find_cp_solution, print_active_operations

n = 6
solution = find_cp_solution(
    M_nodes=n,  # number of qubits
    K_nodes=n,  # number of target nodes
    initial_edges=set(gu.gen_bell_tree(n).edges()),
    target_edges={(0, 1), (0, 2), (2, 3), (2, 4), (4, 5)},
    max_time=5,  # seconds per depth
)
if solution:
    print_active_operations(solution)
    print(solution.cost, solution.proven_optimal)
```

This model uses exactly one operation per step, so it has to be solved for increasing depths. `find_cp_solution` tries depths 1 to 11 (change this with `max_depth`), and `max_time` applies to each depth. Costs here are integers, 100 times the values above.

`solution.status` only describes the depth where the recipe was found. Check `solution.proven_optimal` before calling a result optimal: it is `False` if any depth ran out of time, and `solution.undecided_depths` lists those depths.

### Recipes and costs

Every solver's solution is read into the same format, a list of `Operation(kind, step, i, j)`. These helpers are in `utilities/recipes.py`:

| Function | Use |
|---|---|
| `operations_from_ilp`, `operations_from_cpsat`, `operations_from_z3` | Read a solved model |
| `parse_recipe(["CZ(1,3)", "LC(1)"])` | Read a recipe from strings, as stored in `mir_graphs/` |
| `format_recipe(operations)` | Write a recipe as text |
| `replay(operations, graph)` | Apply a recipe to a graph |
| `success_probability(operations)` | Probability that all CZs and fusions succeed |

The costs and probabilities are defined once, in `utilities/costs.py`. Change them there and every model uses the new values.

## Other scripts

| Command | What it does |
|---|---|
| `python ILP/ilp_latest.py` | Solves a 4-qubit example and prints every step. Writes `quantum_model.lp` to the current folder |
| `python cp/cp.py` | CP-SAT on a 10-qubit tree. Allows up to 10 hours per depth, so lower `max_time` first |
| `python SAT/min_sat.py` | Z3 MaxSAT model on a 10-qubit path. Slow: no result within 60 s |
| `python decomposition/decomposed.py` | Benders-style search with Gurobi callbacks on a 4-qubit target. Takes a few seconds |
| `python shortest-distance-trial/create_graph.py` | Builds every graph reachable from 4 qubits and shows them at http://127.0.0.1:8050 (stop with Ctrl+C) |
| `python shortest-distance-trial/create_graph_isomorphic.py` | Same viewer, with the cheapest path to a 4-qubit ring printed and highlighted |
| `python Rank-width/width.py` | Rank-width of the graphs in `mir_graphs/` (needs SageMath) |

## Tests

Run pytest from the repo root with `python -m pytest`, so that the `SAT` import works. The quick tests take a few seconds:

```bash
python -m pytest utilities ILP/ilp_test.py -k "utilities or LC or node_deletion"
```

To check the CP-SAT model against an exhaustive search of every connected 4- and 6-qubit target (about half a minute), run this after any change to its constraints:

```bash
python -m pytest cp/cp_exact_test.py
```

The other tests solve 8- to 12-qubit models and can take from minutes to hours, so run them one at a time. For example:

```bash
python -m pytest -s cp/cp_test.py::test_cp_accessible
```

## Benchmarks

`benchmark/` compares the ILP and CP-SAT models on 135 instances. The findings are in [benchmark/RESULTS.md](benchmark/RESULTS.md).

| File | Purpose |
|---|---|
| `make_instances.py` | Builds `instances.json` from `mir_graphs/` and the hand-made test cases |
| `make_cpsat_subset.py` | Picks the CP-SAT subset, using the ILP results |
| `run_benchmarks.py run` | Solves instances and writes one CSV row each. Rerunning skips finished instances |
| `run_benchmarks.py summarize` | Turns a results CSV into LaTeX table rows |
| `run_ilp_background.sh`, `run_cpsat_background.sh` | Full runs. The stored ones took about 21 h (ILP) and 1.2 h (CP-SAT) |

The background scripts expect the virtual environment in `.venv`. To start a full ILP run on macOS (create `benchmark/logs` first):

```bash
nohup caffeinate -i benchmark/run_ilp_background.sh > benchmark/logs/ilp.log 2>&1 &
```

Because finished instances are skipped, a full rerun needs a new `--out` file or the old CSV moved away. For all options:

```bash
python benchmark/run_benchmarks.py run --help
```

## Repo layout

| Folder | Contents |
|---|---|
| `ILP/` | ILP models (PuLP + Gurobi) and tests |
| `cp/` | CP-SAT model, depth-search helper and tests |
| `SAT/` | Z3 MaxSAT model and test |
| `decomposition/` | Benders-style decomposition prototype |
| `shortest-distance-trial/` | Exhaustive search over reachable graphs |
| `mir_graphs/` | Reachable 4-, 6- and 8-qubit graphs with their recipes and probabilities |
| `Rank-width/` | Rank-width calculation and saved decomposition trees |
| `utilities/` | Graph operations, recipes, costs, exact search, shortest path and Dash viewer |
| `benchmark/` | Benchmark instances, runner and results |

The graphs used as keys in `mir_graphs/*.json` are unlabelled representatives. To get labelled targets, replay the recipes with `mir_graphs.get_graphs_from_recipes(n)` instead of using the key's edges.

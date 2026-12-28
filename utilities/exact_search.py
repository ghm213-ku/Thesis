"""
Exhaustive search for the cheapest recipes of small targets.

It does not use a solver, so it can be used to check the solver models.
Practical for up to 6 qubits.
"""

import networkx as nx
import queue
from itertools import combinations, count
from typing import Iterator

import costs
import graph_utilities
from recipes import Operation, apply_operation


def get_allowed_operations(G: nx.Graph) -> list[tuple[Operation, int]]:
    """
    List every operation the solver models allow on a graph.

    Args:
        G: networkx graph with nodes 0 to n - 1

    Returns:
        List of (operation, integer cost) tuples
    """
    operations = [(Operation("LC", 0, i), costs.LC_COST_INT) for i in G.nodes()]

    for i, j in combinations(range(len(G)), 2):
        # Two-qubit gates act on qubits of equal parity in different components
        if i % 2 == j % 2 and not nx.has_path(G, i, j):
            operations.append((Operation("CZ", 0, i, j), costs.CZ_COST_INT))
            operations.append((Operation("F", 0, i, j), costs.F_COST_INT))

    return operations


def search_reachable_graphs(n: int) -> Iterator[tuple[nx.Graph, int, int]]:
    """
    Visit every graph reachable from Bell pairs, cheapest first (Dijkstra's algorithm).

    Args:
        n: Number of qubits (must be even)

    Yields:
        (graph, cost, steps) tuples, where steps is the fewest steps at that cost
    """
    graph_queue = queue.PriorityQueue()
    counter = count()
    graph_queue.put((0, 0, next(counter), graph_utilities.gen_bell_tree(n)))

    visited = set()

    while not graph_queue.empty():
        cost, steps, _, G = graph_queue.get()

        edges = frozenset(G.edges())
        if edges in visited:
            continue
        visited.add(edges)
        yield G, cost, steps

        for operation, operation_cost in get_allowed_operations(G):
            new_graph = apply_operation(G, operation)
            graph_queue.put(
                (cost + operation_cost, steps + 1, next(counter), new_graph)
            )


def get_connected_targets(n: int, deleted: int = 0) -> list[tuple[nx.Graph, int, int]]:
    """
    Find the cheapest recipe cost of every connected target, up to isomorphism.

    Args:
        n: Number of qubits (must be even)
        deleted: Number of qubits to delete at the end, so targets have n - deleted nodes

    Returns:
        List of (target, cost, steps) tuples
    """
    targets = []

    for G, cost, steps in search_reachable_graphs(n):
        for nodes in combinations(range(n), deleted):
            target = G.copy()
            target.remove_nodes_from(nodes)
            target = nx.convert_node_labels_to_integers(target)

            if nx.is_connected(target) and not any(
                nx.is_isomorphic(target, other) for other, _, _ in targets
            ):
                targets.append((target, cost, steps))

    return targets

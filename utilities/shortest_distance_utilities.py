from itertools import count

import networkx as nx
import queue


def get_highlighted_items_from_path(path: list) -> tuple[list, list]:
    """
    Extracts the unique nodes from a given path.

    Args:
        path: A list of steps representing the path.

    Returns:
        A list of unique nodes in the path.
    """
    nodes = set()
    edges = []
    for step in path:
        nodes.add(step.get("source"))
        nodes.add(step.get("target"))
        edge = (step.get("source"), step.get("target"))
        if step.get("edge_key") is not None:  # Only multigraph edges have a key
            edge += (step.get("edge_key"),)
        edges.append(edge)
    return list(nodes), edges


# @profile
def get_signature(graph: nx.Graph, is_isomorphic: bool = False) -> tuple:
    """
    Get a unique signature for the graph based on its nodes and edges.

    Args:
        graph: The graph for which to get the signature.
        is_isomorphic: If True, use the isomorphic signature; otherwise, use the standard signature.
    Returns:
        A tuple containing sorted nodes and sorted edges of the graph.
    """
    if is_isomorphic:
        return nx.weisfeiler_lehman_graph_hash(graph)
    return (tuple(sorted(graph.nodes())), tuple(sorted(graph.edges())))


def get_node_index(graph: nx.Graph, graph_index: dict) -> int:
    """
    Get the index of a graph in the graph index.

    Args:
        graph: The graph for which to get the index.
        graph_index: A dictionary mapping graphs to their indices in the meta graph.
    """
    signature = get_signature(graph)
    return graph_index.get(signature, -1)  # Return -1 if the graph is not found


def print_shortest_path(path: list):
    """
    Print the shortest path in a readable format.

    Args:
        path: A list of steps representing the shortest path.
    """
    if not path:
        print(f"No valid path exists .")
        return []
    for step in path:
        print(f"Step: {step.get('source')} -> {step.get('target')}")
        print(f"  Operation : {step.get('operation')})")
        print(f"  Cost      : {step.get('weight')}")
    total_cost = sum(step.get("weight") for step in path)
    print(f"Total Minimum Cost: {total_cost}")


# @profile
def shortest_path(meta_graph: nx.Graph, target_graph: nx.Graph) -> list:
    """
    Find the cheapest path from the start graph (node 0) to a target graph using Dijkstra's algorithm.

    Steps that split a connected component are not allowed.

    Args:
        meta_graph: The graph or multi-graph in which to find the shortest path.
        target_graph: The target graph for the path, matched up to isomorphism.

    Returns:
        A list of steps representing the shortest path, or an empty list if there is none.
    """
    node_queue = queue.PriorityQueue()
    counter = count()
    node_queue.put(
        (0, next(counter), 0, [])
    )  # weight, counter, current_node, path_so_far

    visited = set()

    while not node_queue.empty():
        cumulative_weight, _, current_node, path_so_far = node_queue.get()

        # A node is only final once it leaves the queue. Until then, a cheaper path
        # to it can still be found.
        if current_node in visited:
            continue
        visited.add(current_node)

        current_graph = meta_graph.nodes[current_node]["graph"]
        if nx.is_isomorphic(current_graph, target_graph):
            return path_so_far

        for neighbor in meta_graph.neighbors(current_node):
            if neighbor in visited:
                continue

            neighbor_graph = meta_graph.nodes[neighbor]["graph"]
            if nx.number_connected_components(
                neighbor_graph
            ) > nx.number_connected_components(current_graph):
                continue  # This step would split a component

            edge_data = meta_graph[current_node][neighbor]
            edge_key = None
            if meta_graph.is_multigraph():
                # Parallel edges: use the cheapest operation
                edge_key = min(edge_data, key=lambda k: edge_data[k]["weight"])
                edge_data = edge_data[edge_key]

            step = {
                "source": current_node,
                "target": neighbor,
                "operation": edge_data["operation"],
                "weight": edge_data["weight"],
                "edge_key": edge_key,
            }
            node_queue.put(
                (
                    cumulative_weight + step["weight"],
                    next(counter),
                    neighbor,
                    path_so_far + [step],
                )
            )

    return []  # The target cannot be reached

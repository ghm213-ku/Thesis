import networkx as nx

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from shortest_distance_utilities import shortest_path

START = nx.path_graph(4)
TARGET = nx.star_graph(3)


def create_meta_graph(middle_graph, edges):
    """Create a meta graph with nodes 0 (start), 1 (target) and 2 (middle)."""
    meta_graph = nx.MultiDiGraph()
    for index, graph in enumerate([START, TARGET, middle_graph]):
        meta_graph.add_node(index, graph=graph)
    for source, target, operation, weight in edges:
        meta_graph.add_edge(source, target, operation=operation, weight=weight)
    return meta_graph


def test_cheaper_path_found_after_an_expensive_one():
    edges = [(0, 1, "direct", 5), (0, 2, "first", 1), (2, 1, "second", 1)]
    path = shortest_path(create_meta_graph(nx.cycle_graph(4), edges), TARGET)
    assert [step["operation"] for step in path] == ["first", "second"]


def test_cheapest_parallel_edge_is_used():
    edges = [(0, 1, "expensive", 5), (0, 1, "cheap", 1)]
    path = shortest_path(create_meta_graph(nx.cycle_graph(4), edges), TARGET)
    assert [step["operation"] for step in path] == ["cheap"]


def test_steps_that_split_a_component_are_not_used():
    edges = [(0, 2, "split", 1), (2, 1, "join", 1)]
    assert shortest_path(create_meta_graph(nx.empty_graph(4), edges), TARGET) == []

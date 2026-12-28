import sys
from pathlib import Path

import networkx as nx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import costs
import graph_utilities
from recipes import (
    Operation,
    format_recipe,
    operations_from_values,
    parse_recipe,
    replay,
    success_probability,
)


def test_parse_and_format():
    operations = parse_recipe(["CZ(1, 3)", "LC(1)", "FUSION(0, 2)"])
    assert operations == [
        Operation("CZ", 0, 1, 3),
        Operation("LC", 1, 1),
        Operation("F", 2, 0, 2),
    ]
    assert format_recipe(operations) == "CZ(1,3) LC(1) F(0,2)"


@pytest.mark.parametrize("text", ["XX(1,2)", "CZ(1)", "LC(1,2)", "CZ 1 2", ""])
def test_parse_rejects_bad_operations(text):
    with pytest.raises(ValueError):
        Operation.parse(text, 0)


def test_replay_leaves_initial_graph_unchanged():
    bell_pairs = graph_utilities.gen_bell_tree(4)
    star = replay(parse_recipe(["FUSION(0, 2)"]), bell_pairs)
    assert nx.is_isomorphic(star, nx.star_graph(3))
    assert sorted(bell_pairs.edges()) == [(0, 1), (2, 3)]


def test_replay_deletes_nodes():
    G = replay([Operation("DELETE", 0, 3)], graph_utilities.gen_bell_tree(4))
    assert sorted(G.nodes()) == [0, 1, 2]


def test_operations_from_values_sorts_by_step():
    # Step 10 must come after step 2, and helper variables must be ignored
    values = {
        "y_LC_10_1": 1.0,
        "y_CZ_2_0_4": 1.0,
        "y_F_3_1_3": 0.0,
        "y_CZ_active_2": 1.0,
        "y_dummy_11": 1.0,
        "c_0": 1.0,
        "c_5": 0.0,
        "c_6": None,
    }
    assert format_recipe(operations_from_values(values)) == "CZ(0,4) LC(1) DELETE(5)"


def test_costs_agree():
    assert (costs.CZ_COST_INT, costs.F_COST_INT, costs.LC_COST_INT) == (317, 100, 1)
    operations = parse_recipe(["CZ(1, 3)", "LC(1)", "FUSION(0, 2)"])
    assert success_probability(operations) == pytest.approx(1 / 18)

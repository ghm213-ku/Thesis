"""Operation costs and success probabilities, shared by every model.

The cost of a two-qubit operation is about -log2(success probability), so the
cheapest recipe is the most likely one to succeed. Local complements always
succeed; their small cost only breaks ties in favour of shorter recipes.
"""

CZ_PROBABILITY = 1 / 9
F_PROBABILITY = 1 / 2

CZ_COST = 3.17
F_COST = 1.0
LC_COST = 0.01

# CP-SAT and Z3 need integer costs
INT_SCALE = 100
CZ_COST_INT = round(CZ_COST * INT_SCALE)
F_COST_INT = round(F_COST * INT_SCALE)
LC_COST_INT = round(LC_COST * INT_SCALE)

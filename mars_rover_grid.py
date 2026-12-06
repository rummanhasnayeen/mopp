"""
Mars-rover grid world for the MPCwPC case study: environment, temporal objectives and policy synthesis.

Scenario (a variation of the garden example of Rahmani, Kulkarni and Fu, "Probabilistic Planning with
Partially Ordered Preferences over Temporal Goals"):
  * a rover drives on a grid with ROWS rows and COLS columns (cells are (row, column), row 0 on top);
  * the rover starts at the lander / charger and has a battery for at most `horizon` actions;
  * region A = ice deposit, region B = rock sample site; entering the cell collects the sample;
  * the only stochasticity is actuator slip: the intended move succeeds with probability `p_intended`
    and each perpendicular move happens with probability (1 - p_intended) / 2; a move into a wall leaves
    the rover where it is; the action T (stay) is deterministic.

Temporal objectives (LTLf over the propositions a = "rover is in the ice cell", b = "rover is in the rock
cell"); they are NOT mutually exclusive, a trajectory can satisfy several of them:
  o1  ice, then rock            (!b U a) & F(a & X F b)
  o2  only ice (never rock)     F a & G !b
  o3  never ice until rock      !a U b
  o4  visit ice                 F a

A trajectory is evaluated by a 5-state monitor that tracks the order in which the two regions were first
visited ('N' none, 'A1' ice only so far, 'AB' ice then rock, 'B1' rock only so far, 'BA' rock then ice);
an independent evaluator working directly on the cell sequence is used to cross-check the monitor.

Policy synthesis (used after the preorder has been inferred): for a policy pi, V^pi_i is the probability
that a trajectory under pi satisfies o_i. Under a preorder, the value of the upper closure of o_i is
U^pi_i = sum of V^pi_j over the objectives o_j in the upper closure, i.e. U = V R. A policy that
maximizes lambda . U for a strictly positive weight vector lambda cannot be weak-stochastically dominated
(a dominating policy would have U >= U* componentwise and > in one component, hence a larger weighted sum).
Because the horizon is finite, the weighted problem is solved exactly by backward dynamic programming on
the product of the grid, the monitor and the time step.

Only the standard library is used. Nothing else in the code base is modified.
"""
from __future__ import annotations

import math
import random
from typing import Callable, Dict, List, Sequence, Tuple

# ---------------------------------------------------------------------------------------
# Default environment parameters
# ---------------------------------------------------------------------------------------
ROWS, COLS = 4, 5
START = (3, 0)            # lander / charger, bottom-left
ICE = (1, 2)              # region A
ROCK = (3, 2)             # region B
HORIZON = 8               # battery: at most this many actions
P_INTENDED = 0.8

MOVES = {"N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1)}
PERPENDICULAR = {"N": ("E", "W"), "S": ("E", "W"), "E": ("N", "S"), "W": ("N", "S")}
ACTION_ORDER = ["T", "N", "S", "E", "W"]     # tie-breaking order in the dynamic program (first wins)

OBJECTIVES = ["o1", "o2", "o3", "o4"]
OBJECTIVE_TEXT = {
    "o1": "ice, then rock",
    "o2": "only ice (never rock)",
    "o3": "never ice until rock",
    "o4": "visit ice",
}
OBJECTIVE_LTLF = {
    "o1": "(!b U a) & F(a & X F b)",
    "o2": "F a & G !b",
    "o3": "!a U b",
    "o4": "F a",
}
# ground-truth preorder, written (better, worse): better >= worse
GT_BETTER_WORSE = [("o1", "o2"), ("o1", "o3"), ("o4", "o3")]
# code convention (solver): edge (o, o') means o' >= o
GT_HASSE = [(worse, better) for better, worse in GT_BETTER_WORSE]

MONITOR_STATES = ["N", "A1", "AB", "B1", "BA"]
MONITOR_INDEX = {q: i for i, q in enumerate(MONITOR_STATES)}
MONITOR_TEXT = {
    "N": "neither region visited",
    "A1": "ice visited, rock never visited",
    "AB": "ice first, rock visited later",
    "B1": "rock visited, ice never visited",
    "BA": "rock first, ice visited later",
}


def objective_vector_of_state(q: str) -> Tuple[int, int, int, int]:
    return (int(q == "AB"), int(q == "A1"), int(q in ("B1", "BA")), int(q in ("A1", "AB", "BA")))


OBJ_Q = [objective_vector_of_state(q) for q in MONITOR_STATES]


# ---------------------------------------------------------------------------------------
# Preorder helpers (independent of the environment)
# ---------------------------------------------------------------------------------------
def upper_closures(closure_edges: Sequence[Tuple[str, str]]) -> List[List[int]]:
    """upper[i] = indices j of the objectives o_j with o_j >= o_i (including i itself).
    closure_edges use the solver convention: (o, o') means o' >= o."""
    idx = {o: i for i, o in enumerate(OBJECTIVES)}
    upper = [[i] for i in range(len(OBJECTIVES))]
    for o, o_p in closure_edges:
        upper[idx[o]].append(idx[o_p])
    return [sorted(set(u)) for u in upper]


def lifted(values: Sequence[float], upper: List[List[int]]) -> List[float]:
    return [sum(values[j] for j in upper[i]) for i in range(len(OBJECTIVES))]


def lift_weights(lam: Sequence[float], upper: List[List[int]]) -> List[float]:
    """c with c . V = lam . (V R): objective j collects the weight of every closure that contains it."""
    c = [0.0] * len(OBJECTIVES)
    for i, u in enumerate(upper):
        for j in u:
            c[j] += lam[i]
    return c


def dominates(x: Sequence[float], y: Sequence[float], tol: float = 1e-9) -> bool:
    """x >= y in every component and x > y in at least one (weak-stochastic / Pareto dominance)."""
    return all(a >= b - tol for a, b in zip(x, y)) and any(a > b + tol for a, b in zip(x, y))


def nondominated_flags(vectors: Sequence[Sequence[float]]) -> List[bool]:
    return [not any(dominates(y, x) for j, y in enumerate(vectors) if j != i) for i, x in enumerate(vectors)]


Policy = List[List[List[str]]]     # policy[t][monitor_index][cell_index] = action
Chooser = Callable[[int, int, int, random.Random], str]   # (t, monitor_index, cell_index, rng) -> action


# ---------------------------------------------------------------------------------------
# The environment
# ---------------------------------------------------------------------------------------
class RoverGrid:
    def __init__(self, rows: int = ROWS, cols: int = COLS, start=START, ice=ICE, rock=ROCK,
                 horizon: int = HORIZON, p_intended: float = P_INTENDED):
        self.rows, self.cols = rows, cols
        self.start, self.ice, self.rock = tuple(start), tuple(ice), tuple(rock)
        self.horizon, self.p_intended = horizon, p_intended
        self.cells = [(r, c) for r in range(rows) for c in range(cols)]
        self.cell_index = {cell: i for i, cell in enumerate(self.cells)}
        self.num_cells = len(self.cells)
        # trans[action][cell_index] = [(next_cell_index, prob), ...]
        self.trans = {a: [[(self.cell_index[n], p) for n, p in self.transition_dist(cell, a).items()]
                          for cell in self.cells] for a in ACTION_ORDER}
        # delta[q_index][cell_index] = monitor state index after the rover enters the cell
        self.delta = [[MONITOR_INDEX[self.monitor_step(q, cell)] for cell in self.cells] for q in MONITOR_STATES]
        self.start_monitor = MONITOR_INDEX[self.monitor_step("N", self.start)]
        self.start_index = self.cell_index[self.start]

    # ---- description -----------------------------------------------------------------
    def parameters(self) -> dict:
        return {"rows": self.rows, "cols": self.cols, "start": self.start, "ice": self.ice,
                "rock": self.rock, "horizon": self.horizon, "p_intended": self.p_intended,
                "p_perpendicular_each": (1 - self.p_intended) / 2, "actions": ACTION_ORDER}

    def ascii_map(self) -> str:
        lines = []
        for r in range(self.rows):
            row = []
            for c in range(self.cols):
                cell = (r, c)
                row.append("L" if cell == self.start else "I" if cell == self.ice
                           else "R" if cell == self.rock else ".")
            lines.append(f"  row {r}: " + " ".join(row))
        lines.append("  L = lander (start, charger)   I = ice deposit (region A)   R = rock sample site (region B)")
        return "\n".join(lines)

    # ---- dynamics --------------------------------------------------------------------
    def transition_dist(self, cell, action: str) -> Dict[Tuple[int, int], float]:
        if action == "T":
            return {cell: 1.0}
        out: Dict[Tuple[int, int], float] = {}
        outcomes = [(action, self.p_intended)] + [(d, (1 - self.p_intended) / 2) for d in PERPENDICULAR[action]]
        for d, p in outcomes:
            dr, dc = MOVES[d]
            nxt = (cell[0] + dr, cell[1] + dc)
            if not (0 <= nxt[0] < self.rows and 0 <= nxt[1] < self.cols):
                nxt = cell
            out[nxt] = out.get(nxt, 0.0) + p
        return out

    def check_transition_model(self) -> dict:
        worst = max(abs(sum(p for _, p in self.trans[a][i]) - 1.0)
                    for a in ACTION_ORDER for i in range(self.num_cells))
        return {"max_abs_row_sum_error": worst, "num_cells": self.num_cells, "num_actions": len(ACTION_ORDER),
                "num_nonzero_transitions": sum(len(self.trans[a][i]) for a in ACTION_ORDER
                                               for i in range(self.num_cells))}

    # ---- monitor / objective evaluation ----------------------------------------------
    def monitor_step(self, q: str, cell) -> str:
        if cell == self.ice:
            if q == "N":
                return "A1"
            if q == "B1":
                return "BA"
        elif cell == self.rock:
            if q == "N":
                return "B1"
            if q == "A1":
                return "AB"
        return q

    def monitor_run(self, cells: Sequence[Tuple[int, int]]) -> str:
        q = "N"
        for cell in cells:
            q = self.monitor_step(q, cell)
        return q

    def trajectory_vector(self, cells) -> Tuple[int, int, int, int]:
        return objective_vector_of_state(self.monitor_run(cells))

    def direct_vector(self, cells) -> Tuple[int, int, int, int]:
        """Independent evaluation of o1..o4 on a finite trace, straight from the formulas (no monitor)."""
        ia = next((i for i, c in enumerate(cells) if c == self.ice), None)
        ib = next((i for i, c in enumerate(cells) if c == self.rock), None)
        o1 = ia is not None and ib is not None and ia < ib            # (!b U a) & F(a & X F b)
        o2 = ia is not None and ib is None                            # F a & G !b
        o3 = ib is not None and (ia is None or ib < ia)               # !a U b
        o4 = ia is not None                                           # F a
        return (int(o1), int(o2), int(o3), int(o4))

    def check_monitor(self, num_random: int = 5000, seed: int = 0) -> dict:
        """Monitor vs. direct formula evaluation on random walks of length `horizon`."""
        rng = random.Random(seed)
        mismatches = 0
        for _ in range(num_random):
            cell = self.start
            trace = [cell]
            for _ in range(self.horizon):
                dist = self.transition_dist(cell, rng.choice(ACTION_ORDER))
                cell = rng.choices(list(dist), weights=list(dist.values()))[0]
                trace.append(cell)
            if self.trajectory_vector(trace) != self.direct_vector(trace):
                mismatches += 1
        expected = {"N": (0, 0, 0, 0), "A1": (0, 1, 0, 1), "AB": (1, 0, 0, 1), "B1": (0, 0, 1, 0), "BA": (0, 0, 1, 1)}
        return {"random_traces": num_random, "mismatches": mismatches,
                "state_table_ok": all(objective_vector_of_state(q) == v for q, v in expected.items()),
                "vector_of_state": {q: list(objective_vector_of_state(q)) for q in MONITOR_STATES}}

    # ---- dynamic programming ---------------------------------------------------------
    def synthesize_policy(self, c: Sequence[float]) -> Policy:
        """Maximize the expected terminal reward sum_i c_i * 1[o_i satisfied] by backward induction."""
        n_q = len(MONITOR_STATES)
        terminal = [sum(c[i] * OBJ_Q[q][i] for i in range(len(OBJECTIVES))) for q in range(n_q)]
        J = [[terminal[q]] * self.num_cells for q in range(n_q)]
        policy: Policy = [None] * self.horizon  # type: ignore
        for t in range(self.horizon - 1, -1, -1):
            newJ = [[0.0] * self.num_cells for _ in range(n_q)]
            pa = [[ACTION_ORDER[0]] * self.num_cells for _ in range(n_q)]
            for q in range(n_q):
                dq = self.delta[q]
                for s in range(self.num_cells):
                    best_a, best_v = None, -math.inf
                    for a in ACTION_ORDER:
                        v = 0.0
                        for s2, p in self.trans[a][s]:
                            v += p * J[dq[s2]][s2]
                        if v > best_v + 1e-12:
                            best_v, best_a = v, a
                    newJ[q][s] = best_v
                    pa[q][s] = best_a
            policy[t] = pa
            J = newJ
        return policy

    def final_monitor_distribution(self, policy: Policy) -> List[float]:
        n_q = len(MONITOR_STATES)
        D = [[[1.0 if qf == q else 0.0 for qf in range(n_q)] for _ in range(self.num_cells)] for q in range(n_q)]
        for t in range(self.horizon - 1, -1, -1):
            newD = [[None] * self.num_cells for _ in range(n_q)]  # type: ignore
            for q in range(n_q):
                dq = self.delta[q]
                for s in range(self.num_cells):
                    a = policy[t][q][s]
                    vec = [0.0] * n_q
                    for s2, p in self.trans[a][s]:
                        d = D[dq[s2]][s2]
                        for k in range(n_q):
                            vec[k] += p * d[k]
                    newD[q][s] = vec
            D = newD
        return D[self.start_monitor][self.start_index]

    def value_vector(self, policy: Policy) -> Tuple[List[float], List[float]]:
        """(V = P(o_i satisfied) for i = 1..4, distribution over final monitor states)."""
        dist = self.final_monitor_distribution(policy)
        V = [sum(dist[q] * OBJ_Q[q][i] for q in range(len(MONITOR_STATES))) for i in range(len(OBJECTIVES))]
        return V, dist

    def most_likely_path(self, policy: Policy) -> dict:
        """Follow the policy, always taking the most likely outcome of each action (illustration only)."""
        cell, q = self.start, self.start_monitor
        cells, actions = [cell], []
        for t in range(self.horizon):
            a = policy[t][q][self.cell_index[cell]]
            cell = max(self.transition_dist(cell, a).items(), key=lambda kv: kv[1])[0]
            q = self.delta[q][self.cell_index[cell]]
            cells.append(cell)
            actions.append(a)
        return {"cells": cells, "actions": actions, "final_monitor": MONITOR_STATES[q]}

    # ---- simulation ------------------------------------------------------------------
    def chooser_from_policy(self, policy: Policy) -> Chooser:
        return lambda t, q, s, rng: policy[t][q][s]

    @staticmethod
    def uniform_move_chooser() -> Chooser:
        return lambda t, q, s, rng: rng.choice(["N", "S", "E", "W"])

    def simulate(self, chooser: Chooser, rng: random.Random) -> dict:
        cell, q = self.start, self.start_monitor
        cells, actions = [cell], []
        for t in range(self.horizon):
            a = chooser(t, q, self.cell_index[cell], rng)
            dist = self.transition_dist(cell, a)
            cell = rng.choices(list(dist), weights=list(dist.values()))[0]
            q = self.delta[q][self.cell_index[cell]]
            cells.append(cell)
            actions.append(a)
        return {"cells": cells, "actions": actions, "final_monitor": MONITOR_STATES[q],
                "vector": list(OBJ_Q[q])}

    def estimate_values(self, policy: Policy, num_runs: int, rng: random.Random) -> List[float]:
        counts = [0] * len(OBJECTIVES)
        chooser = self.chooser_from_policy(policy)
        for _ in range(num_runs):
            v = self.simulate(chooser, rng)["vector"]
            for i in range(len(OBJECTIVES)):
                counts[i] += v[i]
        return [c / num_runs for c in counts]


# ---------------------------------------------------------------------------------------
# Weight sweep (shared by the layout scan and by the case study)
# ---------------------------------------------------------------------------------------
def dirichlet(rng: random.Random, k: int, floor: float = 0.02) -> List[float]:
    """Strictly positive weights on the simplex (a floor keeps every weight positive)."""
    g = [rng.gammavariate(1.0, 1.0) for _ in range(k)]
    s = sum(g)
    w = [x / s + floor for x in g]
    t = sum(w)
    return [x / t for x in w]


def sweep(env: RoverGrid, closure_edges, n_raw: int, n_lifted: int, seed: int) -> List[dict]:
    """Compute policies for random positive weights: raw weights on V (ignoring the preorder) and
    weights on the lifted objectives U = V R (using the preorder). Returns one record per weight vector."""
    upper = upper_closures(closure_edges)
    rng = random.Random(seed)
    k = len(OBJECTIVES)
    specs = []
    for i in range(n_raw):
        specs.append(("raw", dirichlet(rng, k)))
    for i in range(n_lifted):
        specs.append(("lifted", dirichlet(rng, k)))
    out = []
    for kind, lam in specs:
        c = list(lam) if kind == "raw" else lift_weights(lam, upper)
        pol = env.synthesize_policy(c)
        V, dist = env.value_vector(pol)
        out.append({"kind": kind, "weights": lam, "policy": pol, "V": V, "dist": dist,
                    "U": lifted(V, upper)})
    return out

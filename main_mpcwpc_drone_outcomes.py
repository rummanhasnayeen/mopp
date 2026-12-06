"""
Drone-delivery verification instance for MPCwPC, outcome-based variant.

Why this variant: the lifted value of an objective is the SUM of the plan's values over
the objective and everything above it. That sum is meaningful when the objectives are
mutually exclusive OUTCOMES of one execution and a plan's value for an outcome is its
probability (here: number of flights out of 100). It is not meaningful for scores on
unrelated criteria (safety, battery, ...), which is the case in the existing
build_drone_delivery_example() in main_mpcwpc.py (kept unchanged).

Instance
  * objectives = 6 flight outcomes (on-time/late x intact/damaged, returned, lost)
  * ground-truth preorder over the outcomes (6 Hasse edges, 10 relations after closure)
  * plans = 10 routes (values = flights per 100 ending in each outcome) plus, for every
    route, a "storm" version in which 40 of every 100 flights are lost and the rest behave
    as usual (0.6 * route, with the lost outcome raised by 40); a storm plan is therefore
    dominated by its own route
  * comparisons = all C(20, 2) = 190 plan pairs, labelled by weak-stochastic dominance
    under the ground-truth preorder
  * the solver sees only plans and labels; we report the recovered preorder, the
    fraction of the ground-truth preorder recovered, and verification of all comparisons.

Logging is the same as the existing case studies: run_single_experiment() writes the
.txt and .json logs into output_mpcwpc/case_study/<title>_<timestamp>/. An additional
<title>_recovery.txt / .json is written into that folder. No LaTeX files are produced.

Existing files are NOT modified; this module only imports from them.
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from itertools import combinations
from typing import Dict, List

import main_mpcwpc as mm
import mpcwpc_holdout_common as hc
from Models.mpcwpc_instance import MPCwPCInstance

# ---------------------------------------------------------------------------------------
# Instance data
# ---------------------------------------------------------------------------------------
OUTCOMES: List[str] = [
    "on_time_intact", "late_intact", "on_time_damaged",
    "late_damaged", "returned", "lost",
]

# flights per 100 ending in each outcome, in the order of OUTCOMES
ROUTES: Dict[str, List[int]] = {
    "route_highway":     [60,  5, 20,  4,  6,  5],
    "route_residential": [15, 65,  3, 10,  6,  1],
    "route_park":        [45,  5, 25,  5, 10, 10],
    "route_direct":      [40, 20, 10, 10, 10, 10],
    "route_cautious":    [10, 40,  2,  8, 38,  2],
    "route_express":     [50, 10, 10, 10, 10, 10],
    "route_rooftop":     [25,  5, 35, 25,  5,  5],
    "route_riverside":   [10, 30, 10, 40,  5,  5],
    "route_hub":         [30, 35,  5,  5, 20,  5],
    "route_tunnel":      [ 5, 45,  5, 15, 25,  5],
}

STORM_KEEP_NUM, STORM_KEEP_DEN = 3, 5      # 60% of the flights behave as usual
STORM_LOST_FLIGHTS = 40                    # 40 of every 100 flights are lost

# Ground-truth Hasse diagram, written as (better, worse); better >= worse.
HASSE_BETTER_WORSE = [
    ("on_time_intact", "late_intact"),
    ("on_time_intact", "on_time_damaged"),
    ("late_intact", "late_damaged"),
    ("on_time_damaged", "late_damaged"),
    ("late_damaged", "lost"),
    ("returned", "lost"),
]


def _storm_values(values: List[int]) -> List[float]:
    """60% of the flights behave as on the route, 40 of every 100 flights are lost.
    Values are exact to one decimal (e.g. 0.6 * 4 = 2.4)."""
    out = []
    for i, v in enumerate(values):
        s = v * STORM_KEEP_NUM / STORM_KEEP_DEN
        if OUTCOMES[i] == "lost":
            s += STORM_LOST_FLIGHTS
        out.append(round(s, 1))
    return out


def build_drone_outcome_example() -> MPCwPCInstance:
    plan_rows: Dict[str, List[float]] = dict(ROUTES)
    for name, vals in ROUTES.items():
        plan_rows[f"{name}_storm"] = _storm_values(vals)

    # every plan is a distribution over the outcomes (flights per 100)
    for name, vals in plan_rows.items():
        assert len(vals) == len(OUTCOMES), name
        assert abs(sum(vals) - 100) < 1e-9, f"{name} sums to {sum(vals)}, expected 100"

    plan_values = {name: dict(zip(OUTCOMES, vals)) for name, vals in plan_rows.items()}

    # code convention: edge (o, o') means o' >= o
    hasse_edges = [(worse, better) for better, worse in HASSE_BETTER_WORSE]
    preorder_edges = mm._generate_transitive_closure(OUTCOMES, hasse_edges)

    plans = list(plan_values.keys())
    comparisons = hc.label_pairs(OUTCOMES, plan_values, list(combinations(plans, 2)), preorder_edges)

    # sanity: every storm plan is strictly dominated by its own route
    label_of = {frozenset((a, b)): (a, b, r) for a, b, r in comparisons}
    for name in ROUTES:
        a, b, r = label_of[frozenset((name, f"{name}_storm"))]
        assert (a, b, r) == (name, f"{name}_storm", 1), f"{name} should dominate its storm plan"

    return MPCwPCInstance(
        objectives=list(OUTCOMES),
        plan_values=plan_values,
        comparisons=comparisons,
        ground_truth_hasse=hasse_edges,
        ground_truth_preorder=preorder_edges,
    )


# ---------------------------------------------------------------------------------------
# Run + log
# ---------------------------------------------------------------------------------------
def run_drone_outcome_example(use_big_m: bool = True, time_limit: float = 300.0) -> dict:
    instance = build_drone_outcome_example()
    n_plans = len(instance.plan_values)
    title = f"Drone Delivery Outcomes ({len(instance.objectives)} outcomes, {n_plans} plans)"
    ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")

    # same folder layout as the existing case studies: output_mpcwpc/case_study/<title>_<ts>/
    run_dir = mm._make_run_dir("case_study", title, ts_str)

    result = mm.run_single_experiment(
        instance, title=title, run_type="case_study", run_dir=run_dir,
        use_big_m=use_big_m, time_limit=time_limit,
    )

    # ---- recovery report -------------------------------------------------------------
    gt = [tuple(e) for e in instance.ground_truth_preorder]
    rec_edges = None
    if result["result"]["feasible"]:
        rec_edges = [tuple(e) for e in result["result"]["preorder_edges"]]
    rec = hc.recovery_metrics(gt, rec_edges)

    label_counts = hc.label_counts(instance.comparisons)

    independent_ok = None
    if rec_edges is not None:
        rec_closure = mm._generate_transitive_closure(instance.objectives, rec_edges)
        independent_ok = mm._check_consistency(
            instance.objectives, instance.plan_values, rec_closure, instance.comparisons)

    report = {
        "title": title,
        "timestamp": ts_str,
        "num_outcomes": len(instance.objectives),
        "num_plans": n_plans,
        "num_comparisons": len(instance.comparisons),
        "label_counts": label_counts,
        "status": result["result"]["status"],
        "num_variables": result["model_stats"]["num_variables"],
        "num_constraints": result["model_stats"]["num_constraints"],
        "solver_preorder_size": result["result"]["preorder_size"],
        "recovery_fraction": rec["fraction"],
        "recovery": rec,
        "solver_verified_all_comparisons": (result.get("verification") or {}).get("verified"),
        "independent_consistency_check": independent_ok,
        "timing": result["timing"],
    }

    safe = title.replace(" ", "_").replace("/", "_")[:50]
    with open(os.path.join(run_dir, f"{safe}_recovery.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    lines = [
        title,
        "=" * 70,
        f"Outcomes: {len(instance.objectives)}   Plans: {n_plans}   Comparisons: {len(instance.comparisons)}",
        f"Labels: preferred={label_counts['preferred']}  incomparable={label_counts['incomparable']}  "
        f"indifferent={label_counts['indifferent']}",
        f"Solver status: {report['status']}   preorder size: {report['solver_preorder_size']}   "
        f"variables: {report['num_variables']}   constraints: {report['num_constraints']}",
        f"Ground-truth preorder size: {rec['gt_size']}",
        f"Recovered (ground-truth relations found / ground truth): {rec['fraction']}",
    ]
    if rec["available"]:
        lines += [
            f"Exact match: {rec['exact_match']}   extra relations: {len(rec['extra_edges'])}   "
            f"missed relations: {len(rec['missed_edges'])}",
            "Extra (recovered, not in ground truth):",
            *[f"  {b} >= {a}" for a, b in rec["extra_edges"]],
            "Missed (in ground truth, not recovered):",
            *[f"  {b} >= {a}" for a, b in rec["missed_edges"]],
        ]
    lines += [
        f"Solver verification (all comparisons reproduced): {report['solver_verified_all_comparisons']}",
        f"Independent consistency check: {independent_ok}",
        f"Total time: {result['timing']['total_time_sec']:.4f} sec",
    ]
    text = "\n".join(lines) + "\n"
    with open(os.path.join(run_dir, f"{safe}_recovery.txt"), "w", encoding="utf-8") as f:
        f.write(text)

    print("\n" + text)
    print(f"Recovery report saved to: {os.path.join(run_dir, safe + '_recovery.txt')}")
    return report


if __name__ == "__main__":
    run_drone_outcome_example()

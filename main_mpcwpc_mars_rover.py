"""
Mars-rover case study for MPCwPC: motivating example, verification instance and policy synthesis.

Scenario: see mars_rover_grid.py (grid world with an ice deposit (A) and a rock sample site (B),
a battery of `horizon` actions, actuator slip, and four temporal objectives that are NOT mutually
exclusive: o1 ice then rock, o2 only ice, o3 never ice until rock, o4 visit ice).
Ground-truth preorder: o1 >= o2, o1 >= o3, o4 >= o3.

What this script does (comparisons are over TRAJECTORIES, as agreed):
  1. Introduction example: four hand-drawn trajectories and four comparisons labelled by the ground truth.
     The MILP infers the preorder; all 4096 relations on four objectives are enumerated to show that the
     recovered preorder is the unique minimum-size consistent preorder.
  2. Verification instance: trajectories simulated on the MDP (single seed). Training comparisons use
     three trajectories of each kind; "testing comparisons" use a fourth, unseen trajectory of each kind.
     Only the training comparisons are given to the MILP; the recovered preorder is compared with the ground
     truth and re-labels the testing comparisons.
  3. Policy synthesis with the inferred preorder: backward dynamic programming on grid x monitor x time with
     random strictly positive weights (a) on the raw objectives (what one does without a preorder: the
     computed policies are Pareto-optimal) and (b) on the lifted objectives U = V R (policies that are
     weak-stochastic nondominated). We report how many Pareto-optimal policies the preorder eliminates.
  4. Safeguards (logged only): the dynamic-programming probabilities are compared with Monte-Carlo
     simulation, and dominance among the computed policies is re-checked with the existing labelling code.

Logging follows the existing case studies: run_single_experiment() writes the .txt and .json logs of the two
MILP runs into output_mpcwpc/case_study/<title>_<timestamp>/; this script adds <title>_report.txt/.json,
_trajectories.json, _policies.json and _figure_data.json to the same folder. No LaTeX files are produced.

Existing files are NOT modified; this module only imports from them.
"""
from __future__ import annotations

import json
import os
import random
import time
from datetime import datetime
from itertools import combinations
from typing import Dict, List, Sequence, Tuple

import main_mpcwpc as mm
import mpcwpc_holdout_common as hc
import mars_rover_grid as mr
from Models.mpcwpc_instance import MPCwPCInstance

OBJECTIVES = mr.OBJECTIVES
Edge = Tuple[str, str]


# ---------------------------------------------------------------------------------------
# Introduction example: four hand-drawn trajectories
# ---------------------------------------------------------------------------------------
INTRO_PATHS: Dict[str, List[Tuple[int, int]]] = {
    "rho1_ice_then_rock": [(3, 0), (2, 0), (1, 0), (1, 1), (1, 2), (2, 2), (3, 2)],
    "rho2_ice_only":      [(3, 0), (2, 0), (1, 0), (1, 1), (1, 2)],
    "rho3_rock_then_ice": [(3, 0), (3, 1), (3, 2), (2, 2), (1, 2)],
    "rho4_rock_only":     [(3, 0), (3, 1), (3, 2)],
}
INTRO_EXPECTED_VECTOR = {
    "rho1_ice_then_rock": (1, 0, 0, 1),
    "rho2_ice_only":      (0, 1, 0, 1),
    "rho3_rock_then_ice": (0, 0, 1, 1),
    "rho4_rock_only":     (0, 0, 1, 0),
}
INTRO_PAIRS = [("rho1_ice_then_rock", "rho2_ice_only"),
               ("rho1_ice_then_rock", "rho3_rock_then_ice"),
               ("rho2_ice_only", "rho4_rock_only"),
               ("rho2_ice_only", "rho3_rock_then_ice")]
INTRO_EXPECTED_LABELS = {frozenset(INTRO_PAIRS[0]): 1, frozenset(INTRO_PAIRS[1]): 1,
                         frozenset(INTRO_PAIRS[2]): 1, frozenset(INTRO_PAIRS[3]): "?"}


def gt_closure() -> List[Edge]:
    return mm._generate_transitive_closure(OBJECTIVES, mr.GT_HASSE)


def vec_to_values(vec: Sequence[float]) -> Dict[str, float]:
    return {o: vec[i] for i, o in enumerate(OBJECTIVES)}


def build_intro_instance(env: mr.RoverGrid) -> Tuple[MPCwPCInstance, dict]:
    values: Dict[str, Dict[str, float]] = {}
    paths_info = {}
    for name, cells in INTRO_PATHS.items():
        moves = len(cells) - 1
        assert moves <= env.horizon, f"{name}: {moves} moves exceed the battery {env.horizon}"
        for a, b in zip(cells, cells[1:]):
            assert abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1, f"{name}: {a}->{b} is not a grid move"
        vec = env.trajectory_vector(cells)
        assert vec == env.direct_vector(cells) == INTRO_EXPECTED_VECTOR[name], f"{name}: unexpected {vec}"
        values[name] = vec_to_values(vec)
        paths_info[name] = {"cells": cells, "moves": moves, "vector": list(vec)}
    comps = hc.label_pairs(OBJECTIVES, values, INTRO_PAIRS, gt_closure())
    for a, b, r in comps:
        assert INTRO_EXPECTED_LABELS[frozenset((a, b))] == r, f"unexpected label for {a},{b}: {r}"
    inst = MPCwPCInstance(objectives=list(OBJECTIVES), plan_values=values, comparisons=comps,
                          ground_truth_hasse=list(mr.GT_HASSE), ground_truth_preorder=gt_closure())
    return inst, paths_info


def is_transitive(rel: set) -> bool:
    for (a, b) in rel:
        for (c, d) in rel:
            if b == c and a != d and (a, d) not in rel:
                return False
    return True


def enumerate_minimum_preorders(objectives: List[str], plan_values, comparisons) -> dict:
    """Brute force over all 2^12 relations on four objectives: which transitive relations are consistent
    with the comparisons, and which of them have the minimum size?"""
    pairs = [(a, b) for a in objectives for b in objectives if a != b]
    consistent = []
    transitive_count = 0
    for mask in range(1 << len(pairs)):
        rel = {pairs[i] for i in range(len(pairs)) if mask >> i & 1}
        if not is_transitive(rel):
            continue
        transitive_count += 1
        # orientation-aware check: label 1 means the FIRST plan dominates the second (the existing
        # mm._check_consistency ignores the orientation, so it is not used here)
        if all(hc.classify_under(objectives, plan_values, a, b, sorted(rel)) == str(r)
               for a, b, r in comparisons):
            consistent.append(sorted(rel))
    smallest = min((len(r) for r in consistent), default=None)
    minimum = [r for r in consistent if len(r) == smallest]
    return {"num_relations_enumerated": 1 << len(pairs), "num_preorders": transitive_count,
            "num_consistent_preorders": len(consistent), "minimum_size": smallest,
            "num_minimum_preorders": len(minimum), "minimum_preorders": minimum}


# ---------------------------------------------------------------------------------------
# Verification instance: trajectories sampled on the MDP
# ---------------------------------------------------------------------------------------
# kinds of trajectory = final monitor state; each kind is sampled from a policy aimed at it, so that
# every kind appears in the sample (like a user who is shown diverse demonstrations)
SAMPLING_SOURCES = {
    "AB": ("policy aimed at o1 (ice, then rock)", [1, 0, 0, 0]),
    "A1": ("policy aimed at o2 (only ice)", [0, 1, 0, 0]),
    "B1": ("policy aimed at o3 (rock; ice never)", [0, 0, 1, 0]),
    "BA": ("policy aimed at o3 and o4 (rock, then ice)", [0, 0, 1, 2]),
    "N": ("uniformly random moves", None),
}


def sample_trajectories(env: mr.RoverGrid, per_kind: int, seed: int, max_tries: int = 50000) -> List[dict]:
    rng = random.Random(seed)
    sample = []
    for kind, (source_text, c) in SAMPLING_SOURCES.items():
        chooser = env.uniform_move_chooser() if c is None else env.chooser_from_policy(env.synthesize_policy(c))
        found, seen, tries = [], set(), 0
        while len(found) < per_kind and tries < max_tries:
            tries += 1
            tr = env.simulate(chooser, rng)
            key = tuple(tr["cells"])
            if tr["final_monitor"] == kind and key not in seen:
                seen.add(key)
                found.append(tr)
        if len(found) < per_kind:
            raise RuntimeError(f"only {len(found)} trajectories of kind {kind} after {tries} simulations")
        for k, tr in enumerate(found, 1):
            tr["kind"] = kind
            tr["source"] = source_text
            tr["name"] = f"tr_{kind}_{k}"
            tr["tries_for_kind"] = tries
            assert tuple(tr["vector"]) == env.trajectory_vector(tr["cells"]) == env.direct_vector(tr["cells"])
            sample.append(tr)
    return sample


def build_verification_instance(env: mr.RoverGrid, sample: List[dict], n_train_per_kind: int):
    train = [t for t in sample if int(t["name"].rsplit("_", 1)[1]) <= n_train_per_kind]
    test = [t for t in sample if int(t["name"].rsplit("_", 1)[1]) > n_train_per_kind]
    values_all = {t["name"]: vec_to_values(t["vector"]) for t in sample}
    values_train = {t["name"]: values_all[t["name"]] for t in train}
    closure = gt_closure()
    train_pairs = list(combinations([t["name"] for t in train], 2))
    test_pairs = list(combinations([t["name"] for t in test], 2))
    train_cmp = hc.label_pairs(OBJECTIVES, values_all, train_pairs, closure)
    test_cmp = hc.label_pairs(OBJECTIVES, values_all, test_pairs, closure)
    inst = MPCwPCInstance(objectives=list(OBJECTIVES), plan_values=values_train, comparisons=train_cmp,
                          ground_truth_hasse=list(mr.GT_HASSE), ground_truth_preorder=closure)
    return inst, values_all, test_cmp, train, test


# ---------------------------------------------------------------------------------------
# Recovery report (same format as the other case studies)
# ---------------------------------------------------------------------------------------
def recovery_block(inst: MPCwPCInstance, result: dict) -> Tuple[dict, List[str]]:
    gt = [tuple(e) for e in inst.ground_truth_preorder]
    rec_edges = [tuple(e) for e in result["result"]["preorder_edges"]] if result["result"]["feasible"] else None
    rec = hc.recovery_metrics(gt, rec_edges)
    consistent = None
    if rec_edges is not None:
        consistent = mm._check_consistency(inst.objectives, inst.plan_values,
                                           mm._generate_transitive_closure(inst.objectives, rec_edges),
                                           inst.comparisons)
    lines = [f"Solver status: {result['result']['status']}   preorder size: {result['result']['preorder_size']}   "
             f"variables: {result['model_stats']['num_variables']}   constraints: {result['model_stats']['num_constraints']}",
             f"Ground-truth preorder size: {rec['gt_size']}   recovered (ground-truth relations found / ground truth): "
             f"{rec['fraction']}"]
    if rec["available"]:
        lines += [f"Exact match: {rec['exact_match']}   extra relations: {len(rec['extra_edges'])}   "
                  f"missed relations: {len(rec['missed_edges'])}",
                  "Recovered relations: " + (", ".join(hc.edge_str(tuple(e)) for e in rec_edges) or "(none)")]
    lines += [f"Solver verification (all comparisons reproduced): "
              f"{(result.get('verification') or {}).get('verified')}",
              f"Independent consistency check: {consistent}",
              f"Construction {result['timing']['construction_time_sec']:.4f} s, solve "
              f"{result['timing']['solver_time_sec']:.4f} s, total {result['timing']['total_time_sec']:.4f} s"]
    return {"recovery": rec, "rec_edges": rec_edges, "independent_consistency_check": consistent}, lines


# ---------------------------------------------------------------------------------------
# Policy synthesis
# ---------------------------------------------------------------------------------------
def dedupe(records: List[dict], decimals: int = 2) -> List[dict]:
    seen, out = set(), []
    for r in records:
        key = tuple(round(x, decimals) for x in r["V"])
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def fmt_vec(v: Sequence[float], nd: int = 3) -> str:
    return "(" + ", ".join(f"{x:.{nd}f}" for x in v) + ")"


def policy_synthesis(env: mr.RoverGrid, preorder_closure: List[Edge], n_weights: int, n_sim: int,
                     seed: int) -> Tuple[dict, List[str]]:
    t0 = time.perf_counter()
    upper = mr.upper_closures(preorder_closure)
    recs = mr.sweep(env, preorder_closure, n_weights, n_weights, seed)
    # the same vectors, one record per distinct behaviour (value vector rounded to 0.01)
    raw_all = dedupe([r for r in recs if r["kind"] == "raw"] + [r for r in recs if r["kind"] == "lifted"])
    V = [r["V"] for r in raw_all]
    U = [r["U"] for r in raw_all]
    pareto = mr.nondominated_flags(V)
    ws = mr.nondominated_flags(U)
    for r, p, w in zip(raw_all, pareto, ws):
        r["pareto"], r["ws_nondominated"] = p, w
    n_pareto, n_ws = sum(pareto), sum(ws)
    eliminated = [r for r in raw_all if r["pareto"] and not r["ws_nondominated"]]

    # ---- the table for the paper: extremes of the nondominated set ---------------------
    ws_set = [r for r in raw_all if r["ws_nondominated"]]
    picks, used = [], set()

    def add(label, rec):
        key = tuple(round(x, 2) for x in rec["V"])
        if key not in used:
            used.add(key)
            picks.append((label, rec))

    for i, o in enumerate(OBJECTIVES):
        add(f"largest U{i + 1}", max(ws_set, key=lambda r: (r["U"][i], sum(r["U"]))))
    add("largest sum of U", max(ws_set, key=lambda r: sum(r["U"])))
    # baseline: what a planner without the preorder returns for equal raw weights
    base_pol = env.synthesize_policy([1.0] * len(OBJECTIVES))
    bV, bdist = env.value_vector(base_pol)
    base = {"kind": "raw", "weights": [1.0] * len(OBJECTIVES), "policy": base_pol, "V": bV, "dist": bdist,
            "U": mr.lifted(bV, upper)}
    base["pareto"] = not any(mr.dominates(v, bV) for v in V)
    dominators = [r for r in ws_set if mr.dominates(r["U"], base["U"])]
    base["ws_dominated_by_computed"] = len(dominators)
    example_dom = max(dominators, key=lambda r: sum(r["U"]) - sum(base["U"])) if dominators else None

    # ---- safeguards -------------------------------------------------------------------
    rng = random.Random(seed + 1)
    sim_rows, worst = [], 0.0
    check_list = [rec for _, rec in picks] + [base]
    for rec in check_list:
        est = env.estimate_values(rec["policy"], n_sim, rng)
        dev = max(abs(a - b) for a, b in zip(est, rec["V"]))
        worst = max(worst, dev)
        sim_rows.append({"V_dp": rec["V"], "V_sim": est, "max_abs_deviation": dev})
    # independent dominance re-check with the existing labelling code
    plan_vals = {f"pol{i}": vec_to_values(r["V"]) for i, r in enumerate(raw_all)}
    names = list(plan_vals)
    max_lift_diff = 0.0
    for i, r in enumerate(raw_all):
        ref = mm._compute_lifted_values(OBJECTIVES, plan_vals[names[i]], preorder_closure)
        max_lift_diff = max(max_lift_diff, max(abs(ref[o] - r["U"][k]) for k, o in enumerate(OBJECTIVES)))
    # the dominance re-check uses values scaled to integers (1e-9 resolution): lifted sums are then exact, so
    # exact ties (equal probabilities reached by different policies) are not broken by floating-point noise
    plan_vals_int = {nm: {o: float(round(v * 1e9)) for o, v in vals.items()} for nm, vals in plan_vals.items()}
    bad_pairs = []
    ws_names = [names[i] for i, r in enumerate(raw_all) if r["ws_nondominated"]]
    for a, b in combinations(ws_names, 2):
        cls = hc.classify_under(OBJECTIVES, plan_vals_int, a, b, preorder_closure)
        if cls in ("1", "-1"):
            bad_pairs.append((a, b, cls))
    not_dominated_by_ws = []
    for i, r in enumerate(raw_all):
        if r["pareto"] and not r["ws_nondominated"]:
            if not any(hc.classify_under(OBJECTIVES, plan_vals_int, w, names[i], preorder_closure) == "1"
                       for w in ws_names):
                not_dominated_by_ws.append(names[i])
    lifted_nondom = [r for r in raw_all if r["kind"] == "lifted" and not r["ws_nondominated"]]
    safeguards = {
        "num_simulation_runs_per_policy": n_sim,
        "max_abs_deviation_dp_vs_simulation": worst,
        "simulation_rows": sim_rows,
        "max_abs_difference_lifted_values_vs_existing_code": max_lift_diff,
        "dominating_pairs_inside_nondominated_set": bad_pairs,
        "eliminated_policies_not_dominated_by_a_nondominated_one": not_dominated_by_ws,
        "lifted_weight_policies_that_are_dominated": len(lifted_nondom),
    }

    elapsed = time.perf_counter() - t0
    summary = {
        "preorder_closure": [list(e) for e in preorder_closure],
        "upper_closures": {OBJECTIVES[i]: [OBJECTIVES[j] for j in u] for i, u in enumerate(upper)},
        "num_weight_vectors": 2 * n_weights, "weights_per_kind": n_weights, "seed": seed,
        "distinct_policies_rounded_to_0.01": len(raw_all),
        "pareto_optimal": n_pareto, "weak_stochastic_nondominated": n_ws,
        "pareto_but_dominated_under_preorder": len(eliminated),
        "seconds": elapsed,
    }

    lines = ["Preorder used for planning (upper closures): " +
             "; ".join(f"{o}^ = {{{', '.join(summary['upper_closures'][o])}}}" for o in OBJECTIVES),
             f"Weights: {n_weights} raw (Dirichlet, floor 0.02) + {n_weights} lifted, seed {seed}; "
             f"horizon {env.horizon}; dynamic program tie-break order {mr.ACTION_ORDER}",
             f"Distinct policies (value vector rounded to 0.01): {len(raw_all)}",
             f"  Pareto-optimal among them (no preorder): {n_pareto}",
             f"  weak-stochastic nondominated (inferred preorder): {n_ws}",
             f"  Pareto-optimal but dominated under the preorder (eliminated): {len(eliminated)}",
             "",
             "Representative nondominated policies (V = P(o1..o4 satisfied), U = lifted values):"]
    for label, rec in picks:
        mp = env.most_likely_path(rec["policy"])
        dist = {mr.MONITOR_STATES[q]: round(rec["dist"][q], 3) for q in range(len(mr.MONITOR_STATES))}
        lines += [f"  [{label}] ({rec['kind']} weights {fmt_vec(rec['weights'], 2)})",
                  f"      V = {fmt_vec(rec['V'])}   U = {fmt_vec(rec['U'])}",
                  f"      final kind of trajectory: {dist}",
                  f"      most likely path: {' '.join(f'{r}{c}' for r, c in mp['cells'])}   actions: {''.join(mp['actions'])}"]
    mp = env.most_likely_path(base_pol)
    lines += ["",
              f"Without the preorder (equal raw weights): V = {fmt_vec(bV)}   U = {fmt_vec(base['U'])}   "
              f"Pareto-optimal among computed: {base['pareto']}",
              f"  most likely path: {' '.join(f'{r}{c}' for r, c in mp['cells'])}   actions: {''.join(mp['actions'])}",
              f"  dominated under the preorder by {len(dominators)} computed nondominated policies"]
    if example_dom:
        lines += [f"  example dominating policy: V = {fmt_vec(example_dom['V'])}   U = {fmt_vec(example_dom['U'])}"]
    lines += ["",
              "Safeguards:",
              f"  DP vs {n_sim} simulated runs per policy: max |deviation| = {worst:.4f}"
              f"   (binomial standard error at most {0.5 / n_sim ** 0.5:.4f})",
              f"  lifted values vs mm._compute_lifted_values: max |difference| = {max_lift_diff:.2e}",
              f"  dominating pairs inside the nondominated set (classified by the existing code): {len(bad_pairs)}",
              f"  eliminated Pareto policies not dominated by a nondominated one: {len(not_dominated_by_ws)}",
              f"  lifted-weight policies that turned out dominated: {len(lifted_nondom)}"]
    details = {"summary": summary, "safeguards": safeguards, "records": raw_all, "picks": picks,
               "baseline": base, "example_dominator": example_dom}
    return details, lines


def jsonable_policy_record(env: mr.RoverGrid, rec: dict, label: str = None) -> dict:
    mp = env.most_likely_path(rec["policy"])
    out = {"kind": rec["kind"], "weights": rec["weights"], "V": rec["V"], "U": rec["U"],
           "final_kind_distribution": {mr.MONITOR_STATES[q]: rec["dist"][q] for q in range(len(mr.MONITOR_STATES))},
           "pareto_optimal": rec.get("pareto"), "weak_stochastic_nondominated": rec.get("ws_nondominated"),
           "most_likely_path": mp["cells"], "most_likely_actions": mp["actions"]}
    if label:
        out["label"] = label
    return out


# ---------------------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------------------
def run_mars_rover_case_study(use_big_m: bool = True, time_limit: float = 300.0, seed: int = 0,
                              n_train_per_kind: int = 3, per_kind: int = 4, n_weights: int = 150,
                              n_sim: int = 20000) -> dict:
    env = mr.RoverGrid()
    title = f"Mars Rover Case Study ({env.rows}x{env.cols} grid, horizon {env.horizon})"
    ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = mm._make_run_dir("case_study", title, ts_str)
    safe = title.replace(" ", "_").replace("/", "_")[:50]
    report: List[str] = [title, "=" * 70, f"Timestamp: {ts_str}   seed: {seed}", "",
                         "1. ENVIRONMENT", mr.RoverGrid.ascii_map(env),
                         f"  parameters: {env.parameters()}",
                         f"  transition model check: {env.check_transition_model()}"]
    mon = env.check_monitor(seed=seed)
    report += [f"  objective monitor vs direct formula evaluation on {mon['random_traces']} random traces: "
               f"{mon['mismatches']} mismatches; state table ok: {mon['state_table_ok']}",
               "  objectives (not mutually exclusive):"]
    report += [f"    {o}: {mr.OBJECTIVE_TEXT[o]}   LTLf: {mr.OBJECTIVE_LTLF[o]}" for o in OBJECTIVES]
    report += ["  value vector of each kind of trajectory (o1, o2, o3, o4):"]
    report += [f"    {q:>2} ({mr.MONITOR_TEXT[q]}): {mon['vector_of_state'][q]}" for q in mr.MONITOR_STATES]
    report += [f"  ground-truth preorder: " + ", ".join(f"{b} >= {w}" for b, w in mr.GT_BETTER_WORSE),
               f"  ground-truth closure ({len(gt_closure())} relations): " +
               ", ".join(hc.edge_str(e) for e in gt_closure())]
    assert mon["mismatches"] == 0 and mon["state_table_ok"]

    # ---- 2. introduction example ------------------------------------------------------
    intro_inst, intro_paths = build_intro_instance(env)
    report += ["", "2. INTRODUCTION EXAMPLE (4 trajectories, 4 comparisons)"]
    for name, info in intro_paths.items():
        report.append(f"  {name}: {info['moves']} moves, values {info['vector']}, path "
                      + " ".join(f"{r}{c}" for r, c in info["cells"]))
    report.append("  comparisons: " + "; ".join(f"({a}, {b}, {r})" for a, b, r in intro_inst.comparisons))
    intro_result = mm.run_single_experiment(intro_inst, title="Mars Rover Intro Sample", run_type="case_study",
                                            run_dir=run_dir, use_big_m=use_big_m, time_limit=time_limit)
    intro_rec, intro_lines = recovery_block(intro_inst, intro_result)
    report += ["  " + l for l in intro_lines]
    enum = enumerate_minimum_preorders(OBJECTIVES, intro_inst.plan_values, intro_inst.comparisons)
    report += [f"  brute force over {enum['num_relations_enumerated']} relations: {enum['num_preorders']} are preorders; "
               f"{enum['num_consistent_preorders']} are consistent with the comparisons; minimum size "
               f"{enum['minimum_size']}; number of minimum-size consistent preorders: {enum['num_minimum_preorders']}"]
    for r in enum["minimum_preorders"]:
        report.append("    minimum preorder: " + ", ".join(hc.edge_str(tuple(e)) for e in r))
    # which comparisons are needed? drop each one in turn and count the minimum preorders again
    needed = {}
    for k in range(len(intro_inst.comparisons)):
        sub = [c for i, c in enumerate(intro_inst.comparisons) if i != k]
        e2 = enumerate_minimum_preorders(OBJECTIVES, intro_inst.plan_values, sub)
        needed[k] = e2["num_minimum_preorders"]
        a, b, r = intro_inst.comparisons[k]
        report.append(f"  without ({a}, {b}, {r}): {e2['num_minimum_preorders']} minimum-size preorder(s), "
                      f"size {e2['minimum_size']}")

    # ---- 3. verification instance -----------------------------------------------------
    sample = sample_trajectories(env, per_kind, seed)
    ver_inst, values_all, test_cmp, train, test = build_verification_instance(env, sample, n_train_per_kind)
    counts = hc.label_counts(ver_inst.comparisons)
    report += ["", f"3. VERIFICATION INSTANCE ({len(train)} training and {len(test)} testing trajectories)",
               "  trajectories simulated on the MDP, grouped by the kind of trajectory (final monitor state):"]
    for t in sample:
        role = "train" if t in train else "test"
        report.append(f"    {t['name']} [{role}] values {t['vector']} from {t['source']}: "
                      + " ".join(f"{r}{c}" for r, c in t["cells"]))
    report += [f"  training comparisons: {len(ver_inst.comparisons)}  (preferred {counts['preferred']}, "
               f"incomparable {counts['incomparable']}, indifferent {counts['indifferent']})",
               f"  testing comparisons: {len(test_cmp)}  {hc.label_counts(test_cmp)}"]
    ver_result = mm.run_single_experiment(ver_inst, title="Mars Rover Verification Sample", run_type="case_study",
                                          run_dir=run_dir, use_big_m=use_big_m, time_limit=time_limit)
    ver_rec, ver_lines = recovery_block(ver_inst, ver_result)
    report += ["  " + l for l in ver_lines]
    held = hc.heldout_eval(OBJECTIVES, values_all, test_cmp, ver_rec["rec_edges"])
    report += [f"  testing comparisons reproduced by the recovered preorder: {held['fraction']}   by label: {held['by_gt_label']}"]
    rec_closure = mm._generate_transitive_closure(OBJECTIVES, ver_rec["rec_edges"] or [])
    same_as_gt = ver_rec["recovery"].get("exact_match")

    # ---- 4. policy synthesis ----------------------------------------------------------
    plan_closure = rec_closure if ver_rec["rec_edges"] is not None else gt_closure()
    report += ["", "4. POLICY SYNTHESIS WITH THE INFERRED PREORDER",
               f"  inferred preorder equals the ground truth: {same_as_gt}"]
    syn, syn_lines = policy_synthesis(env, plan_closure, n_weights, n_sim, seed)
    report += ["  " + l for l in syn_lines]

    # ---- files ------------------------------------------------------------------------
    traj_json = {"intro": intro_paths, "intro_comparisons": [list(c) for c in intro_inst.comparisons],
                 "verification_sample": [{k: v for k, v in t.items() if k != "tries_for_kind"} for t in sample],
                 "training": [t["name"] for t in train], "testing": [t["name"] for t in test],
                 "training_comparisons": [list(c) for c in ver_inst.comparisons],
                 "testing_comparisons": [list(c) for c in test_cmp]}
    with open(os.path.join(run_dir, f"{safe}_trajectories.json"), "w", encoding="utf-8") as f:
        json.dump(traj_json, f, indent=2)
    pol_json = {"summary": syn["summary"], "safeguards": syn["safeguards"],
                "representatives": [jsonable_policy_record(env, rec, label) for label, rec in syn["picks"]],
                "baseline_equal_raw_weights": jsonable_policy_record(env, syn["baseline"], "equal raw weights"),
                "example_dominating_policy": (jsonable_policy_record(env, syn["example_dominator"])
                                              if syn["example_dominator"] else None),
                "all_distinct_policies": [jsonable_policy_record(env, r) for r in syn["records"]]}
    with open(os.path.join(run_dir, f"{safe}_policies.json"), "w", encoding="utf-8") as f:
        json.dump(pol_json, f, indent=2)
    fig = {"environment": env.parameters(), "objectives": {o: {"text": mr.OBJECTIVE_TEXT[o], "ltlf": mr.OBJECTIVE_LTLF[o]}
                                                           for o in OBJECTIVES},
           "ground_truth_hasse_better_worse": mr.GT_BETTER_WORSE,
           "recovered_preorder_edges": ver_rec["rec_edges"], "intro_recovered_edges": intro_rec["rec_edges"],
           "intro_paths": {k: v["cells"] for k, v in intro_paths.items()}}
    with open(os.path.join(run_dir, f"{safe}_figure_data.json"), "w", encoding="utf-8") as f:
        json.dump(fig, f, indent=2)
    summary = {"title": title, "timestamp": ts_str, "seed": seed, "environment": env.parameters(),
               "intro": {"recovery": intro_rec["recovery"], "enumeration": enum,
                         "independent_consistency_check": intro_rec["independent_consistency_check"],
                         "timing": intro_result["timing"], "model_stats": intro_result["model_stats"]},
               "verification": {"num_training_comparisons": len(ver_inst.comparisons),
                                "training_label_counts": counts, "num_testing_comparisons": len(test_cmp),
                                "recovery": ver_rec["recovery"],
                                "independent_consistency_check": ver_rec["independent_consistency_check"],
                                "testing": {k: v for k, v in held.items() if k != "rows"},
                                "timing": ver_result["timing"], "model_stats": ver_result["model_stats"]},
               "planning": {"summary": syn["summary"], "safeguards": {k: v for k, v in syn["safeguards"].items()
                                                                      if k != "simulation_rows"}}}
    with open(os.path.join(run_dir, f"{safe}_report.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    text = "\n".join(report) + "\n"
    with open(os.path.join(run_dir, f"{safe}_report.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    print("\n" + text)
    print(f"Report saved to: {os.path.join(run_dir, safe + '_report.txt')}")
    return summary


if __name__ == "__main__":
    run_mars_rover_case_study()

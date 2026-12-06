"""
Scalability test A, hold-out variant (MPCwPC).

For every number of objectives n:
  * a master pool of 1000 random plans (values 1..10) over up to max(n) objectives
    is generated once; iteration n uses the first n objectives of every plan,
  * 2C plans are sampled from the pool (C = 3n) and paired -> training comparisons,
  * H = ceil(0.1 * C) further pairs are drawn from plans NOT used for training
    (so none of their plans was seen by the solver) -> held-out comparisons,
  * labels of both sets come from the ground-truth preorder (star, as in the
    existing Scalability A: every o_i >= ... o_1, closure size n-1),
  * the solver (updated MPCwPCILPSolver) sees ONLY the training comparisons,
  * we report the fraction of the ground-truth preorder that was recovered and
    the fraction of held-out comparisons consistent with the recovered preorder.
"""
from __future__ import annotations

import json
import math
import os
import random
from datetime import datetime
from typing import List

import main_mpcwpc as mm
from Models.mpcwpc_instance import MPCwPCInstance
import mpcwpc_holdout_common as hc


def run_holdout_a(
    objective_range: List[int] = None,
    comparisons_multiplier: int = 3,
    holdout_fraction: float = 0.1,
    pool_size: int = 1000,
    use_big_m: bool = True,
    time_limit: float = 300.0,
    seed_base: int = 42,
    base_dir: str = hc.OUTPUT_BASE_DIR,
):
    if objective_range is None:
        objective_range = list(range(10, 101, 5))   # same default grid as existing A

    max_obj = max(objective_range)
    ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = hc.make_run_dir("holdout_a", "increasing_objectives", ts_str, base_dir)

    pool = hc.make_pool(pool_size, max_obj, random.Random(seed_base))
    with open(os.path.join(run_dir, "pool.json"), "w", encoding="utf-8") as f:
        json.dump({"pool_seed": seed_base, "pool_size": pool_size,
                   "num_objectives": max_obj, "value_range": [1, 10],
                   "plans": pool}, f)

    all_results = []
    summary_path = os.path.join(run_dir, "holdout_a_summary.json")

    def save_summary():
        summary = {
            "timestamp": ts_str,
            "variant": "A_holdout",
            "mode": "big_m" if use_big_m else "indicator",
            "time_limit_sec": time_limit,
            "pool_size": pool_size,
            "comparisons_multiplier": comparisons_multiplier,
            "holdout_fraction": holdout_fraction,
            "seed_base": seed_base,
            "experiments": all_results,
        }
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        hc.write_table_a(summary, os.path.join(run_dir, "holdout_a_table.tex"))
        return summary

    for step_idx, n_obj in enumerate(objective_range):
        n_comp = n_obj * comparisons_multiplier
        n_held = math.ceil(holdout_fraction * n_comp)
        objectives = [f"o_{i+1}" for i in range(n_obj)]

        # ground truth: same star preorder as the existing Scalability A
        hasse = [(objectives[i], objectives[0]) for i in range(1, n_obj)]
        gt = mm._generate_transitive_closure(objectives, hasse)

        # sampling: training and held-out plans are disjoint by construction
        rng = random.Random(seed_base + step_idx)
        train_idx, held_idx = hc.sample_disjoint_pairs(pool_size, n_comp, n_held, rng)

        train_plans = sorted({i for pr in train_idx for i in pr})
        held_plans = sorted({i for pr in held_idx for i in pr})
        assert not (set(train_plans) & set(held_plans)), "train/held-out plans overlap"

        plan_vals = {hc.plan_name(i): hc.plan_values_from_pool(pool, i, objectives)
                     for i in train_plans + held_plans}
        train_pairs = [(hc.plan_name(a), hc.plan_name(b)) for a, b in train_idx]
        held_pairs = [(hc.plan_name(a), hc.plan_name(b)) for a, b in held_idx]

        train_triples = hc.label_pairs(objectives, plan_vals, train_pairs, gt)
        held_triples = hc.label_pairs(objectives, plan_vals, held_pairs, gt)

        instance = MPCwPCInstance(
            objectives=objectives,
            plan_values={hc.plan_name(i): plan_vals[hc.plan_name(i)] for i in train_plans},
            comparisons=train_triples,
            ground_truth_hasse=hasse,
            ground_truth_preorder=gt,
        )
        # no leakage: solver instance contains no held-out plan
        assert not (set(instance.plan_values) & {hc.plan_name(i) for i in held_plans})
        assert len(instance.comparisons) == n_comp

        title = f"HoldoutA_n_obj={n_obj}_n_comp={n_comp}"
        result = mm.run_single_experiment(
            instance, title=title, run_type="holdout_a", run_dir=run_dir,
            use_big_m=use_big_m, time_limit=time_limit,
        )

        train_counts = hc.label_counts(train_triples)
        rec_edges = None
        if result["result"]["feasible"]:
            rec_edges = [tuple(e) for e in result["result"]["preorder_edges"]]

        rec = hc.recovery_metrics(gt, rec_edges)
        held = hc.heldout_eval(objectives, plan_vals, held_triples, rec_edges)

        hc.write_iteration_report(
            os.path.join(run_dir, hc.safe_title(title)), title,
            header={"num_objectives": n_obj, "training_comparisons": n_comp,
                    "testing_comparisons": n_held, "pool_size": pool_size,
                    "training_plans": len(train_plans), "testing_plans": len(held_plans),
                    "testing_plans_disjoint_from_training": True},
            gt_edges=gt, rec_edges=rec_edges, rec=rec, held=held,
            held_triples=held_triples, train_counts=train_counts,
            solver_status=result["result"]["status"])

        status = result["result"]["status"]
        entry = {
            "num_objectives": n_obj,
            "num_comparisons": n_comp,
            "num_heldout": n_held,
            "num_plans": result["inputs"]["num_plans"],
            "num_variables": result["model_stats"]["num_variables"],
            "num_constraints": result["model_stats"]["num_constraints"],
            "status": status,
            "preorder_size": result["result"]["preorder_size"],
            "preferred_count": train_counts["preferred"],
            "incomparable_count": train_counts["incomparable"],
            "indifferent_count": train_counts["indifferent"],
            "construction_time_sec": result["timing"]["construction_time_sec"],
            "solver_time_sec": result["timing"]["solver_time_sec"],
            "total_time_sec": result["timing"]["total_time_sec"],
            "verified_on_training": (result.get("verification") or {}).get("verified"),
            "recovery": {k: v for k, v in rec.items()
                         if k not in ("extra_edges", "missed_edges")},
            "num_extra_edges": None if rec["extra_edges"] is None else len(rec["extra_edges"]),
            "num_missed_edges": None if rec["missed_edges"] is None else len(rec["missed_edges"]),
            "heldout": {k: v for k, v in held.items() if k != "rows"},
        }
        all_results.append(entry)
        save_summary()

        print(f"  >> n={n_obj} C={n_comp} Te={n_held} status={status} "
              f"build={entry['construction_time_sec']:.1f}s solve={entry['solver_time_sec']:.1f}s "
              f"recovered={rec['fraction']} pass={held['fraction']}")

        if status == "TIME_LIMIT":
            print(f"  >> Time limit reached at n_obj={n_obj}. Stopping (as in existing A).")
            break

    summary = save_summary()
    print(f"\nSummary saved to: {summary_path}")
    print(f"LaTeX table saved to: {os.path.join(run_dir, 'holdout_a_table.tex')}")
    return summary, run_dir


if __name__ == "__main__":
    run_holdout_a()

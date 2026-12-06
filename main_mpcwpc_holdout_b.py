"""
Scalability test B, hold-out variant (MPCwPC).

  * fixed number of objectives (default 10), a pool of 1000 random plans,
  * 100 training pairs (200 plans) and 10 held-out pairs (20 further plans that
    appear in none of the training pairs) are sampled from the pool ONCE and kept
    fixed over all iterations (no informative pairs are added),
  * the ground-truth Hasse graph grows every iteration (5, 10, 15, ... edges);
    after each growth step the transitive closure is recomputed and the labels of
    all training and held-out pairs are recomputed from it (plans stay the same),
  * the solver (updated MPCwPCILPSolver) sees ONLY the 100 training comparisons,
  * per iteration we report the fraction of the ground-truth preorder recovered
    and the fraction of held-out comparisons consistent with the recovered preorder.

Edge schedule: all unordered objective pairs are shuffled and given a random
direction (so a pair is never added in both directions, as in the existing B);
each iteration adds the next `edge_increment` edges.
"""
from __future__ import annotations

import json
import os
import random
from datetime import datetime
from typing import List, Tuple

import main_mpcwpc as mm
from Models.mpcwpc_instance import MPCwPCInstance
import mpcwpc_holdout_common as hc


def run_holdout_b(
    num_objectives: int = 10,
    num_comparisons: int = 100,
    num_heldout: int = 10,
    pool_size: int = 1000,
    initial_edges: int = 5,
    edge_increment: int = 5,
    use_big_m: bool = True,
    time_limit: float = 300.0,
    seed: int = 42,
    base_dir: str = hc.OUTPUT_BASE_DIR,
    max_iterations: int = None,
):
    objectives = [f"o_{i+1}" for i in range(num_objectives)]
    ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = hc.make_run_dir(
        "holdout_b", f"fixed_{num_objectives}obj_growing_preorder_holdout", ts_str, base_dir)

    # ---- pool and fixed samples (all derived from the single seed) ----
    pool = hc.make_pool(pool_size, num_objectives, random.Random(seed))
    with open(os.path.join(run_dir, "pool.json"), "w", encoding="utf-8") as f:
        json.dump({"seed": seed, "pool_size": pool_size,
                   "num_objectives": num_objectives, "value_range": [1, 10],
                   "plans": pool}, f)

    train_idx, held_idx = hc.sample_disjoint_pairs(
        pool_size, num_comparisons, num_heldout, random.Random(seed + 1))
    train_plans = sorted({i for pr in train_idx for i in pr})
    held_plans = sorted({i for pr in held_idx for i in pr})
    assert not (set(train_plans) & set(held_plans)), "train/held-out plans overlap"
    assert len(train_plans) == 2 * num_comparisons and len(held_plans) == 2 * num_heldout

    plan_vals = {hc.plan_name(i): hc.plan_values_from_pool(pool, i, objectives)
                 for i in train_plans + held_plans}
    train_pairs = [(hc.plan_name(a), hc.plan_name(b)) for a, b in train_idx]
    held_pairs = [(hc.plan_name(a), hc.plan_name(b)) for a, b in held_idx]
    train_plan_values = {hc.plan_name(i): plan_vals[hc.plan_name(i)] for i in train_plans}

    # ---- deterministic edge schedule ----
    edge_rng = random.Random(seed + 2)
    unordered = [(objectives[i], objectives[j])
                 for i in range(num_objectives) for j in range(i + 1, num_objectives)]
    edge_rng.shuffle(unordered)
    schedule: List[Tuple[str, str]] = [
        (a, b) if edge_rng.random() < 0.5 else (b, a) for a, b in unordered]

    all_results = []
    summary_path = os.path.join(run_dir, "holdout_b_summary.json")

    def save_summary():
        summary = {
            "timestamp": ts_str,
            "variant": "B_holdout",
            "mode": "big_m" if use_big_m else "indicator",
            "fixed_objectives": num_objectives,
            "fixed_comparisons": num_comparisons,
            "fixed_heldout_comparisons": num_heldout,
            "pool_size": pool_size,
            "time_limit_sec": time_limit,
            "seed": seed,
            "training_plans": train_plans,
            "testing_plans": held_plans,
            "experiments": all_results,
        }
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        hc.write_table_b(summary, os.path.join(run_dir, "holdout_b_table.tex"))
        return summary

    hasse: List[Tuple[str, str]] = []
    num_to_add = initial_edges
    iteration = 0
    while len(hasse) < len(schedule):
        if max_iterations is not None and iteration >= max_iterations:
            break
        iteration += 1
        hasse = schedule[:min(len(schedule), len(hasse) + num_to_add)]
        gt = mm._generate_transitive_closure(objectives, hasse)
        num_hasse, num_trans = len(hasse), len(gt)

        train_triples = hc.label_pairs(objectives, plan_vals, train_pairs, gt)
        held_triples = hc.label_pairs(objectives, plan_vals, held_pairs, gt)
        assert len(train_triples) == num_comparisons

        instance = MPCwPCInstance(
            objectives=objectives,
            plan_values=train_plan_values,
            comparisons=train_triples,
            ground_truth_hasse=hasse,
            ground_truth_preorder=gt,
        )
        assert not (set(instance.plan_values) & {hc.plan_name(i) for i in held_plans})

        title = f"HoldoutB_hasse={num_hasse}_trans={num_trans}"
        result = mm.run_single_experiment(
            instance, title=title, run_type="holdout_b", run_dir=run_dir,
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
            header={"iteration": iteration, "num_objectives": num_objectives,
                    "hasse_edges": num_hasse, "transitive_edges": num_trans,
                    "training_comparisons": num_comparisons,
                    "testing_comparisons": num_heldout,
                    "training_plans": len(train_plans), "testing_plans": len(held_plans),
                    "testing_plans_disjoint_from_training": True},
            gt_edges=gt, rec_edges=rec_edges, rec=rec, held=held,
            held_triples=held_triples, train_counts=train_counts,
            solver_status=result["result"]["status"])

        status = result["result"]["status"]
        entry = {
            "iteration": iteration,
            "num_hasse_edges": num_hasse,
            "num_transitive_edges": num_trans,
            "hasse_edges": [list(e) for e in hasse],
            "num_comparisons": num_comparisons,
            "num_heldout": num_heldout,
            "num_plans": result["inputs"]["num_plans"],
            "num_variables": result["model_stats"]["num_variables"],
            "num_constraints": result["model_stats"]["num_constraints"],
            "status": status,
            "solver_preorder_size": result["result"]["preorder_size"],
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

        print(f"  >> iter={iteration} hasse={num_hasse} trans={num_trans} "
              f"pref={train_counts['preferred']} incomp={train_counts['incomparable']} "
              f"indiff={train_counts['indifferent']} status={status} "
              f"build={entry['construction_time_sec']:.1f}s solve={entry['solver_time_sec']:.1f}s "
              f"recovered={rec['fraction']} pass={held['fraction']}")

        if status == "TIME_LIMIT":
            print(f"  >> Time limit reached at {num_hasse} hasse edges. Stopping.")
            break

        num_to_add = edge_increment

    summary = save_summary()
    print(f"\nSummary saved to: {summary_path}")
    print(f"LaTeX table saved to: {os.path.join(run_dir, 'holdout_b_table.tex')}")
    return summary, run_dir


if __name__ == "__main__":
    run_holdout_b()

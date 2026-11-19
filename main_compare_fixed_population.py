"""
Fixed-population variant of the MOPP-DEC vs MORNP-DEC comparison experiment.

Unlike main_compare_mopp_mornp.py's sweeps (which build a fresh, small
random pool -- and a fresh hidden Omega* -- every round), this variant
builds ONE large population (POPULATION_SIZE plans, one fixed Omega*) a
single time, then draws each round's MOPP-DEC comparisons directly from
that full population (no subset restriction, so comparison supply is
never a limiting factor). MORNP-DEC's P+/P- classification for a round is
then built from exactly the set of plans that round's MOPP-Full
comparisons actually touched -- not an independently-drawn subset -- so
both solvers are evaluated on literally the same set of plans every round,
sharing the same population values and the same (now round-invariant)
Omega*.

This file is purely additive: it only imports from CaseStudies/*.py and
Solvers/*.py (all unmodified) and reuses main_compare_mopp_mornp.py's
_extract_solver_summary() helper as-is. No existing file is changed.
"""

import os
import json
import time
from datetime import datetime

from CaseStudies.MoppMornpComparisonCaseStudy import (
    SharedPool,
    build_shared_pool,
    derive_mopp_instance,
    extend_mopp_comparisons,
    derive_mornp_instance,
)
from Solvers.moppdec_sat_solver import solve_with_optimal_k
from Solvers.mornpdec_optimal_search import solve_mornpdec_with_optimal_t
from main_compare_mopp_mornp import _extract_solver_summary

# Experiment setup
POPULATION_SIZE = 2000
NUM_OBJECTIVES = 30
OMEGA_STAR_SIZE = 8
NUM_ROUNDS = 10
BASE_HALF_COMPARISONS = 15
HALF_COMPARISONS_INCREMENT = 15
LABEL_MIX = (0.034, 0.20, 0.766)  # (r=1, r=0, r=?)
SEED = 42
MORNP_TIME_LIMIT_SEC = 300

SUMMARY_LOG_DIR = "compare_fixed_population_summary"


def _touched_plans(comparisons) -> list:
    """Distinct plans appearing as either endpoint of any comparison."""
    touched = set()
    for p, q, _ in comparisons:
        touched.add(p)
        touched.add(q)
    return sorted(touched)


def run_fixed_population_sweep(
    num_rounds: int = NUM_ROUNDS,
    *,
    population_size: int = POPULATION_SIZE,
    num_objectives: int = NUM_OBJECTIVES,
    omega_star_size: int = OMEGA_STAR_SIZE,
    base_half_comparisons: int = BASE_HALF_COMPARISONS,
    half_comparisons_increment: int = HALF_COMPARISONS_INCREMENT,
    label_mix=LABEL_MIX,
    seed: int = SEED,
    mornp_time_limit_sec: float = MORNP_TIME_LIMIT_SEC,
    verbose: bool = True,
) -> dict:
    """
    Build ONE fixed population (population_size plans, one Omega*), then
    run num_rounds of increasing comparison-count scale on it. Per round:
      1) derive_mopp_instance() draws MOPP-Half's comparisons directly
         from the FULL population (pool.plans = all population_size
         plans), solved.
      2) extend_mopp_comparisons() extends that same sample to MOPP-Full
         (2x the comparison count), also drawing from the full
         population, solved.
      3) The set of plans touched by MOPP-Full's comparisons becomes
         MORNP-DEC's classification population for that round (a
         sub-pool sharing the same values/Omega*, not an independently
         drawn subset), solved.
    Omega* is fixed once for the whole sweep (it is intrinsic to the one
    population built up front), unlike the earlier sweeps' fresh Omega*
    per round.
    """
    if verbose:
        print(f"Building fixed population: {population_size} plans, "
              f"{num_objectives} objectives, |Omega*|={omega_star_size}, seed={seed}")

    pool = build_shared_pool(
        num_objectives=num_objectives,
        num_plans=population_size,
        omega_star_size=omega_star_size,
        seed=seed,
    )
    if verbose:
        print(f"Fixed Omega* (used for every round): {pool.omega_star}")

    sweep_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    rounds_out = []

    for i in range(num_rounds):
        if i > 0:
            time.sleep(1.1)

        half_comparisons = base_half_comparisons + i * half_comparisons_increment
        full_comparisons = half_comparisons * 2

        if verbose:
            print(f"\n### Round {i + 1}/{num_rounds}: "
                  f"half={half_comparisons}, full={full_comparisons} ###")

        # Step 1: MOPP-Half, drawn from the full population.
        half_instance, half_meta = derive_mopp_instance(
            pool=pool,
            num_comparisons=half_comparisons,
            label_mix=label_mix,
            seed=seed + 1 + i * 10,
        )
        half_solve_start = time.perf_counter()
        half_search = solve_with_optimal_k(half_instance, verbose=False)
        half_total_solve_time = time.perf_counter() - half_solve_start
        half_summary = _extract_solver_summary(half_search)

        # Step 2: extend to MOPP-Full, also drawn from the full population.
        full_instance, full_meta = extend_mopp_comparisons(
            pool=pool,
            previous_metadata=half_meta,
            new_num_comparisons=full_comparisons,
            label_mix=label_mix,
            seed=seed + 2 + i * 10,
        )
        full_solve_start = time.perf_counter()
        full_search = solve_with_optimal_k(full_instance, verbose=False)
        full_total_solve_time = time.perf_counter() - full_solve_start
        full_summary = _extract_solver_summary(full_search)

        # Step 3: MORNP-DEC on exactly the plans MOPP-Full's comparisons
        # touched -- same values/Omega*, not an independently drawn subset.
        touched = _touched_plans(full_meta["comparisons"])
        sub_pool = SharedPool(
            objectives=pool.objectives,
            plans=touched,
            values=pool.values,
            omega_star=pool.omega_star,
            seed=pool.seed,
        )
        mornp_instance, mornp_meta = derive_mornp_instance(pool=sub_pool)
        mornp_solve_start = time.perf_counter()
        mornp_search = solve_mornpdec_with_optimal_t(
            mornp_instance, verbose=False, time_limit_sec=mornp_time_limit_sec
        )
        mornp_total_solve_time = time.perf_counter() - mornp_solve_start
        mornp_summary = _extract_solver_summary(mornp_search)

        round_data = {
            "round": i + 1,
            "num_objectives": num_objectives,
            "omega_star_size": omega_star_size,
            "omega_star": pool.omega_star,
            "num_touched_plans": len(touched),
            "mopp_half": {
                "num_comparisons": half_comparisons,
                "achieved_label_mix": half_meta["achieved_label_mix"],
                "optimal_t": half_summary["optimal_t"],
                "omega_size": half_summary["omega_size"],
                "omega": half_summary["omega"],
                "num_vars": half_summary["num_vars_at_optimal"],
                "num_clauses": half_summary["num_clauses_at_optimal"],
                "total_solve_time_sec": half_total_solve_time,
            },
            "mopp_full": {
                "num_comparisons": full_comparisons,
                "achieved_label_mix": full_meta["achieved_label_mix"],
                "optimal_t": full_summary["optimal_t"],
                "omega_size": full_summary["omega_size"],
                "omega": full_summary["omega"],
                "num_vars": full_summary["num_vars_at_optimal"],
                "num_clauses": full_summary["num_clauses_at_optimal"],
                "total_solve_time_sec": full_total_solve_time,
            },
            "mornp": {
                "positive_count": mornp_meta["positive_count"],
                "negative_count": mornp_meta["negative_count"],
                "optimal_t": mornp_summary["optimal_t"],
                "omega_size": mornp_summary["omega_size"],
                "omega": mornp_summary["omega"],
                "certified_minimal": mornp_summary["certified_minimal"],
                "timed_out": mornp_summary["timed_out"],
                "num_vars": mornp_summary["num_vars_at_optimal"],
                "num_clauses": mornp_summary["num_clauses_at_optimal"],
                "total_solve_time_sec": mornp_total_solve_time,
            },
        }
        rounds_out.append(round_data)

        if verbose:
            print(f"  touched plans: {len(touched)}")
            print(f"  MOPP half: t={half_summary['optimal_t']}, |Omega|={half_summary['omega_size']}")
            print(f"  MOPP full: t={full_summary['optimal_t']}, |Omega|={full_summary['omega_size']}")
            print(f"  MORNP:     t={mornp_summary['optimal_t']}, |Omega|={mornp_summary['omega_size']}, "
                  f"certified={mornp_summary['certified_minimal']}, timed_out={mornp_summary['timed_out']}")

    os.makedirs(SUMMARY_LOG_DIR, exist_ok=True)
    out_path = os.path.join(SUMMARY_LOG_DIR, f"fixed_population_sweep_{sweep_timestamp}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rounds_out, f, indent=2)

    if verbose:
        print(f"\nFixed-population sweep summary saved to: {out_path}")

    return {"summary_path": out_path, "rounds": rounds_out, "omega_star": pool.omega_star}


if __name__ == "__main__":
    run_fixed_population_sweep()

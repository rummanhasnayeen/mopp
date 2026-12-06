"""
Common helpers for the MPCwPC hold-out experiments (variants of Scalability A and B).

Design (see the plan agreed with the user):
  * A pool of random plans is generated once; plans for the solver instance
    ("training" plans) and plans for the held-out check are sampled from it,
    always disjointly. Held-out pairs therefore use plans the solver never saw.
  * Only the training comparisons are given to the solver (no leakage).
  * The recovered preorder is compared with the ground-truth preorder
    (fraction of ground-truth edges recovered) and used to re-label the
    held-out pairs (fraction that stays consistent).
  * Nothing in the existing code base is modified; labelling and closure
    helpers are imported from main_mpcwpc so labels follow exactly the same
    definition as in the existing experiments.

Edge convention (same as the solver): an edge (o, o') means x[o, o'] = 1,
i.e. o' >= o ("o' is at least as good as o").
"""
from __future__ import annotations

import json
import os
import random
from typing import Dict, List, Optional, Sequence, Tuple

import main_mpcwpc as mm  # imports only; main_mpcwpc has a __main__ guard

OUTPUT_BASE_DIR = "output_mpcwpc_holdout"

Edge = Tuple[str, str]
Triple = Tuple[str, str, object]


# --------------------------------------------------------------------------
# directories / formatting
# --------------------------------------------------------------------------
def make_run_dir(run_type: str, identifier: str, ts_str: str,
                 base_dir: str = OUTPUT_BASE_DIR) -> str:
    safe_id = identifier.replace(" ", "_").replace("/", "_")[:60]
    run_dir = os.path.join(base_dir, run_type, f"{safe_id}_{ts_str}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def edge_str(e: Edge) -> str:
    o, o_p = e
    return f"{o_p} >= {o}"


# --------------------------------------------------------------------------
# pool and sampling
# --------------------------------------------------------------------------
def make_pool(num_plans: int, num_objectives: int, rng: random.Random,
              value_range: Tuple[int, int] = (1, 10)) -> List[List[int]]:
    """pool[i][j] = value of plan i on objective j (1-based names o_{j+1})."""
    return [[rng.randint(*value_range) for _ in range(num_objectives)]
            for _ in range(num_plans)]


def plan_name(idx: int) -> str:
    return f"p{idx}"


def plan_values_from_pool(pool: List[List[int]], idx: int,
                          objectives: Sequence[str]) -> Dict[str, int]:
    return {o: pool[idx][j] for j, o in enumerate(objectives)}


def sample_disjoint_pairs(pool_size: int, n_train_pairs: int, n_held_pairs: int,
                          rng: random.Random):
    """
    Draw 2*(n_train_pairs + n_held_pairs) distinct pool indices without
    replacement; the first 2*n_train_pairs form the training pairs, the rest
    the held-out pairs. Training and held-out plans are therefore disjoint.
    """
    need = 2 * (n_train_pairs + n_held_pairs)
    if need > pool_size:
        raise ValueError(f"pool of {pool_size} plans too small: need {need}")
    idx = rng.sample(range(pool_size), need)
    train = [(idx[2 * i], idx[2 * i + 1]) for i in range(n_train_pairs)]
    off = 2 * n_train_pairs
    held = [(idx[off + 2 * i], idx[off + 2 * i + 1]) for i in range(n_held_pairs)]
    return train, held


# --------------------------------------------------------------------------
# labelling (identical definition to the existing experiments)
# --------------------------------------------------------------------------
def label_pairs(objectives: List[str],
                plan_vals: Dict[str, Dict[str, float]],
                pairs: Sequence[Tuple[str, str]],
                preorder_closure: List[Edge]) -> List[Triple]:
    """Label each pair under a (closed) preorder; orient so that label 1 means
    the first plan dominates the second."""
    out: List[Triple] = []
    for a, b in pairs:
        la = mm._compute_lifted_values(objectives, plan_vals[a], preorder_closure)
        lb = mm._compute_lifted_values(objectives, plan_vals[b], preorder_closure)
        r, swap = mm._determine_comparison_label(la, lb, objectives)
        out.append((b, a, r) if swap else (a, b, r))
    return out


def classify_under(objectives: List[str],
                   plan_vals: Dict[str, Dict[str, float]],
                   a: str, b: str, closure_edges: List[Edge]) -> str:
    """Label of the ordered pair (a, b) under a preorder:
    '1' a dominates b, '-1' b dominates a, '0' indifferent, '?' incomparable."""
    la = mm._compute_lifted_values(objectives, plan_vals[a], closure_edges)
    lb = mm._compute_lifted_values(objectives, plan_vals[b], closure_edges)
    r, swap = mm._determine_comparison_label(la, lb, objectives)
    if r == 1:
        return "-1" if swap else "1"
    return str(r)


def label_counts(triples: Sequence[Triple]) -> Dict[str, int]:
    c = {"preferred": 0, "incomparable": 0, "indifferent": 0}
    for _, _, r in triples:
        if r == 1:
            c["preferred"] += 1
        elif r == 0:
            c["indifferent"] += 1
        else:
            c["incomparable"] += 1
    return c


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def recovery_metrics(gt_edges: Sequence[Edge], rec_edges: Optional[Sequence[Edge]]) -> dict:
    """Fraction of the ground-truth preorder (transitive closure) recovered."""
    G = {tuple(e) for e in gt_edges}
    if rec_edges is None:
        return {"available": False, "gt_size": len(G), "recovered_size": None,
                "gt_edges_recovered": None, "recall": None, "precision": None,
                "fraction": "---", "extra_edges": None, "missed_edges": None,
                "exact_match": None}
    R = {tuple(e) for e in rec_edges}
    tp = len(G & R)
    return {
        "available": True,
        "gt_size": len(G),
        "recovered_size": len(R),
        "gt_edges_recovered": tp,
        "recall": (tp / len(G)) if G else 1.0,
        "precision": (tp / len(R)) if R else None,
        "fraction": f"{tp}/{len(G)}",
        "extra_edges": sorted(R - G),
        "missed_edges": sorted(G - R),
        "exact_match": R == G,
    }


def heldout_eval(objectives: List[str],
                 plan_vals: Dict[str, Dict[str, float]],
                 held_triples: Sequence[Triple],
                 rec_edges: Optional[Sequence[Edge]]) -> dict:
    """
    Re-label every held-out pair under the recovered preorder and compare with
    its ground-truth label. A pair is consistent iff the labels coincide
    (the four labels are mutually exclusive).
    """
    def run(edges: Sequence[Edge]):
        closure = mm._generate_transitive_closure(objectives, list(edges))
        rows, ok = [], 0
        by_label = {"1": [0, 0], "0": [0, 0], "?": [0, 0]}
        for a, b, r in held_triples:
            cls = classify_under(objectives, plan_vals, a, b, closure)
            good = (cls == str(r))
            ok += good
            by_label[str(r)][1] += 1
            by_label[str(r)][0] += good
            rows.append({"pair": [a, b], "gt_label": r, "label_under_preorder": cls,
                         "consistent": good})
        return rows, ok, by_label

    H = len(held_triples)
    out = {
        "num_heldout": H,
        "gt_label_distribution": label_counts(held_triples),
    }
    if rec_edges is None:
        out.update({"available": False, "consistent": None, "fraction": "---",
                    "by_gt_label": None, "rows": None})
    else:
        rows, ok, by = run(rec_edges)
        out.update({"available": True, "consistent": ok, "fraction": f"{ok}/{H}",
                    "by_gt_label": {k: f"{v[0]}/{v[1]}" for k, v in by.items()},
                    "rows": rows})
    return out


# --------------------------------------------------------------------------
# per-iteration report
# --------------------------------------------------------------------------
def write_iteration_report(path_base: str, title: str, header: dict,
                           gt_edges: Sequence[Edge], rec_edges: Optional[Sequence[Edge]],
                           rec: dict, held: dict, held_triples: Sequence[Triple],
                           train_counts: dict, solver_status: str) -> None:
    lines = []
    lines.append("=" * 70)
    lines.append(f"TESTING-COMPARISON REPORT: {title}")
    lines.append("=" * 70)
    for k, v in header.items():
        lines.append(f"{k}: {v}")
    lines.append(f"Solver status: {solver_status}")
    lines.append(f"Training comparison labels: {train_counts}")
    lines.append(f"Testing comparison labels (ground truth): {held['gt_label_distribution']}")
    lines.append("")
    lines.append("--- Ground-truth preorder recovery ---")
    lines.append(f"Ground-truth preorder size |G|: {rec['gt_size']}")
    if rec["available"]:
        lines.append(f"Recovered preorder size |R|: {rec['recovered_size']}")
        lines.append(f"Recovered ground-truth edges |G∩R|: {rec['gt_edges_recovered']}")
        lines.append(f"Fraction of ground truth recovered: {rec['fraction']} = {rec['recall']:.4f}")
        p = rec["precision"]
        lines.append(f"Precision |G∩R|/|R|: {('%.4f' % p) if p is not None else 'n/a'}")
        lines.append(f"Exact match R == G: {rec['exact_match']}")
        lines.append(f"Missed ground-truth edges ({len(rec['missed_edges'])}): "
                     f"{[edge_str(e) for e in rec['missed_edges']]}")
        lines.append(f"Extra (non-ground-truth) edges ({len(rec['extra_edges'])}): "
                     f"{[edge_str(e) for e in rec['extra_edges']]}")
    else:
        lines.append("No feasible solution: recovery not available.")
    lines.append("")
    lines.append("--- Testing comparisons (plans never given to the solver) ---")
    lines.append(f"Testing comparisons: {held['num_heldout']}")
    if held["available"]:
        lines.append(f"Consistent with recovered preorder: {held['fraction']}")
        lines.append(f"  by ground-truth label (1=preferred,0=indifferent,?=incomparable): "
                     f"{held['by_gt_label']}")
        for row in held["rows"]:
            a, b = row["pair"]
            lines.append(f"  ({a}, {b}) gt={row['gt_label']} "
                         f"under_recovered={row['label_under_preorder']} "
                         f"consistent={row['consistent']}")
    else:
        lines.append("No feasible solution: testing check not available.")
    text = "\n".join(lines) + "\n"
    with open(path_base + "_holdout.txt", "w", encoding="utf-8") as f:
        f.write(text)
    with open(path_base + "_holdout.json", "w", encoding="utf-8") as f:
        json.dump({"title": title, "header": header, "solver_status": solver_status,
                   "train_label_counts": train_counts,
                   "ground_truth_edges": [list(e) for e in gt_edges],
                   "recovered_edges": None if rec_edges is None else [list(e) for e in rec_edges],
                   "recovery": rec, "heldout": held,
                   "heldout_pairs": [list(t) for t in held_triples]},
                  f, indent=2)
    print(text)


def safe_title(title: str) -> str:
    """Same file-name rule as run_single_experiment."""
    return title.replace(" ", "_").replace("/", "_")[:50]


# --------------------------------------------------------------------------
# LaTeX tables (paper style, same tabular conventions as the existing tables)
# --------------------------------------------------------------------------
def _status_short(status: str) -> str:
    return "Opt." if status == "OPTIMAL" else ("TL" if status == "TIME_LIMIT" else status)


def write_table_a(summary: dict, path: str) -> str:
    rows = []
    for e in summary["experiments"]:
        opt = "True" if e["status"] == "OPTIMAL" else "False"
        rows.append(
            f'{e["num_objectives"]} & {e["num_comparisons"]} & {e["num_heldout"]} & '
            f'{e["num_variables"]:,} & {e["num_constraints"]:,} & '
            f'{e["construction_time_sec"]:.2f} & {e["solver_time_sec"]:.2f} & '
            f'{e["recovery"]["fraction"]} & {e["heldout"]["fraction"]} & {opt} \\\\')
    body = "\n".join(rows)
    tex = (r"""\begin{table}[tbp]
\centering
\caption{Scalability Test A with testing comparisons: instance size, runtime, ground-truth recovery and testing consistency for \MPCwPCDEC.
N: objectives, C: training comparisons, Te.: testing comparisons on unseen plans,
Vars: variables, Cons.: constraints, CT: construction time (s), ST: solver time (s),
Rec.: ground-truth preorder edges recovered / ground-truth preorder size,
Pass: testing comparisons consistent with the recovered preorder / testing comparisons,
Opt.: optimality status.}
\label{tab:mpcwpc_scalability_testing_a}
\footnotesize
\setlength{\tabcolsep}{1.0pt}
\renewcommand{\arraystretch}{0.85}
\begin{tabular}{|c|c|c|c|c|c|c|c|c|c|}
\hline
\textbf{N} & \textbf{C} & \textbf{Te.} & \textbf{Vars} & \textbf{Cons.} & \textbf{CT} & \textbf{ST} & \textbf{Rec.} & \textbf{Pass} & \textbf{Opt.}\\
\hline
""" + body.replace("\n", "\n") + r"""
\hline
\end{tabular}
\end{table}
""")
    with open(path, "w", encoding="utf-8") as f:
        f.write(tex)
    return tex


def write_table_b(summary: dict, path: str) -> str:
    n = summary["fixed_objectives"]
    C = summary["fixed_comparisons"]
    H = summary["fixed_heldout_comparisons"]
    rows = []
    for e in summary["experiments"]:
        rows.append(
            f'{e["iteration"]} & {e["num_hasse_edges"]} & {e["num_transitive_edges"]} & '
            f'{e["preferred_count"]} & {e["incomparable_count"]} & '
            f'{e["num_variables"]:,} & {e["num_constraints"]:,} & '
            f'{e["construction_time_sec"]:.1f} & {e["solver_time_sec"]:.1f} & '
            f'{e["recovery"]["fraction"]} & {e["heldout"]["fraction"]} & '
            f'{_status_short(e["status"])} \\\\')
    body = "\n\\hline\n".join(rows)
    tex = (r"""\begin{table}[tb]
\centering
\caption{Scalability Test~B with testing comparisons: %d objectives, %d fixed training comparisons, %d fixed testing comparisons on unseen plans, growing ground-truth preorder, %d\,s time limit. H: Hasse edges; T: transitive edges; Pr.: preferred training comparisons; Inc.: incomparable training comparisons (the remaining training comparisons are indifferent); Vars: variables; Cons.: constraints; CT: construction time (s); ST: solver time (s); Rec.: ground-truth preorder edges recovered / ground-truth preorder size; Pass: testing comparisons consistent with the recovered preorder / testing comparisons; TL: time limit exceeded.}
\label{tab:scalability_b_testing}
\footnotesize
\setlength{\tabcolsep}{1.0pt}
\renewcommand{\arraystretch}{0.85}
\begin{tabular}{|c|c|c|c|c|r|r|c|c|c|c|c|}
\hline
\textbf{It.} & \textbf{H} & \textbf{T} & \textbf{Pr.} & \textbf{Inc.} &
\textbf{Vars} & \textbf{Cons.} & \textbf{CT} & \textbf{ST} &
\textbf{Rec.} & \textbf{Pass} & \textbf{Status} \\
\hline
""" % (n, C, H, int(summary["time_limit_sec"])) + body + r"""
\hline
\end{tabular}%
\end{table}
""")
    with open(path, "w", encoding="utf-8") as f:
        f.write(tex)
    return tex

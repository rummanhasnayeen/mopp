"""
Generate side-by-side TikZ figures (ground-truth preorder | recovered preorder)
for one instance of the hold-out Scalability A and one of Scalability B.

Reads the *_holdout.json files written by main_mpcwpc_holdout_{a,b}.py and writes
.tex files to output_mpcwpc_holdout/figures/.

Conventions (same as the paper's Hasse-style diagrams): an arrow o -> o'
means o' >= o; self-loops and transitive edges are omitted (transitive reduction).
Edge styles in the recovered panel:
    solid black   relation also implied by the ground truth
    dashed orange relation NOT implied by the ground truth (extra)
    dotted gray   ground-truth relation missing from the recovered preorder
"""
import glob
import json
import os
import sys

BASE = "output_mpcwpc_holdout"


def closure(edges):
    E = {tuple(e) for e in edges}
    nodes = {x for e in E for x in e}
    ch = True
    while ch:
        ch = False
        for (a, b) in list(E):
            for (c, d) in list(E):
                if b == c and a != d and (a, d) not in E:
                    E.add((a, d))
                    ch = True
    return E


def reduction(edges):
    """transitive reduction of an acyclic edge set; 2-cycles are kept as pairs."""
    E = {tuple(e) for e in edges}
    nodes = {x for e in E for x in e}
    out = set()
    for (a, b) in E:
        if (b, a) in E:           # equivalence pair: keep (drawn as double arrow)
            out.add((a, b))
            continue
        redundant = any((a, c) in E and (c, b) in E and c not in (a, b)
                        and (c, a) not in E and (b, c) not in E for c in nodes)
        if not redundant:
            out.add((a, b))
    return out


def node_tex(name):
    return "$o_{%s}$" % name.split("_")[1]


def emit_panel(title, pos, edges, style_of, xshift, nid_prefix):
    L = []
    L.append(r"\begin{scope}[xshift=%.2fcm]" % xshift)
    for n, (x, y) in pos.items():
        L.append(r"  \node[obj] (%s%s) at (%.2f,%.2f) {%s};" % (nid_prefix, n.split('_')[1], x, y, node_tex(n)))
    drawn = set()
    for (a, b, st) in edges:
        if (b, a) in drawn:
            continue
        both = any((e[0] == b and e[1] == a) for e in [(x[0], x[1]) for x in edges])
        arrow = "<->" if both else "->"
        L.append(r"  \draw[%s, %s] (%s%s) -- (%s%s);" % (arrow, st, nid_prefix, a.split('_')[1], nid_prefix, b.split('_')[1]))
        drawn.add((a, b))
    return L


PREAMBLE_NOTE = r"""% Needs in the preamble:
%   \usepackage{tikz}
%   \usetikzlibrary{arrows.meta}
"""

STYLES = r"""\tikzset{
  obj/.style={circle, draw=black, thick, minimum size=5.6mm, inner sep=0pt, font=\scriptsize, fill=white},
  keep/.style={black, thick},
  extra/.style={orange!85!black, thick, dash pattern=on 3pt off 1.6pt},
  miss/.style={gray, thick, dotted},
  >={Stealth[length=1.7mm]}
}"""


def build_figure(label, caption, gt_edges, rec_edges, pos, titles, scale=1.0, width=4.6):
    G = {tuple(e) for e in gt_edges}
    R = {tuple(e) for e in rec_edges}
    GC, RC = closure(G), closure(R)
    gt_red = sorted(reduction(G))
    rec_red = sorted(reduction(R))

    # left panel: all ground-truth reduction edges, solid
    left = [(a, b, "keep") for (a, b) in gt_red]
    # right panel: recovered reduction edges (solid if implied by GT, else extra) + missing GT edges
    right = []
    for (a, b) in rec_red:
        right.append((a, b, "keep" if (a, b) in GC else "extra"))
    for (a, b) in gt_red:
        if (a, b) not in RC:
            right.append((a, b, "miss"))

    L = [PREAMBLE_NOTE.rstrip("\n"), r"\begin{figure}[t]", r"\centering",
         r"\resizebox{\columnwidth}{!}{%", r"\begin{tikzpicture}[scale=%.2f]" % scale, STYLES]
    L += emit_panel(titles[0], pos, left, None, 0, "g")
    cx = (min(x for x, _ in pos.values()) + max(x for x, _ in pos.values())) / 2
    ty = min(y for _, y in pos.values()) - 0.95
    L.append(r"  \node[font=\small] at (%.2f,%.2f) {%s};" % (cx, ty, titles[0]))
    L.append(r"\end{scope}")
    L += emit_panel(titles[1], pos, right, None, width, "r")
    L.append(r"  \node[font=\small] at (%.2f,%.2f) {%s};" % (cx, ty, titles[1]))
    L.append(r"\end{scope}")
    L.append(r"\end{tikzpicture}%")
    L.append(r"}")
    L.append(r"\caption{%s}" % caption)
    L.append(r"\label{%s}" % label)
    L.append(r"\end{figure}")
    return "\n".join(L) + "\n", gt_red, rec_red, right


def latest(kind):
    return sorted(glob.glob(os.path.join(BASE, kind, "*/")))[-1]


def main():
    os.makedirs(os.path.join(BASE, "figures"), exist_ok=True)

    # ---------------- A: n = 10 ----------------
    runA = latest("holdout_a")
    d = json.load(open(os.path.join(runA, "HoldoutA_n_obj=10_n_comp=30_holdout.json")))
    import math
    pos = {"o_1": (0.0, 0.0)}
    leaves = ["o_%d" % i for i in range(2, 11)]
    for k, o in enumerate(leaves):
        ang = math.radians(90 - k * 360.0 / len(leaves))
        pos[o] = (1.55 * math.cos(ang), 1.55 * math.sin(ang))
    capA = (r"Scalability Test~A ($n{=}10$ objectives, $30$ training comparisons): ground-truth preorder (left) "
            r"and the preorder recovered by the solver (right), drawn as Hasse-style diagrams "
            r"(an arrow $o\rightarrow o'$ means $o'\succeq o$). In the recovered preorder, solid arrows are "
            r"relations implied by the ground truth ($7$ of $9$ recovered), the dashed orange double arrow is a relation not in the "
            r"ground truth, and dotted gray arrows are ground-truth relations that were not recovered.")
    texA, gr, rr, right = build_figure("fig:testing_a_preorders", capA, d["ground_truth_edges"],
                                       d["recovered_edges"], pos,
                                       ("(a) Ground truth", "(b) Recovered"))
    open(os.path.join(BASE, "figures", "fig_testing_a_preorders.tex"), "w").write(texA)
    print("A GT reduction:", gr); print("A R  reduction:", rr); print("A right panel:", right)

    # ---------------- B: iteration 2 (10 Hasse edges, closure 19) ----------------
    runB = latest("holdout_b")
    d = json.load(open(os.path.join(runB, "HoldoutB_hasse=10_trans=19_holdout.json")))
    pos = {  # layers from the longest chain in the ground truth; arrows point upward
        "o_4": (-0.4, 0.0), "o_1": (1.6, 0.0), "o_7": (3.4, 0.0),
        "o_6": (0.9, 1.3), "o_5": (2.3, 1.3), "o_2": (3.8, 1.3),
        "o_3": (0.5, 2.6), "o_8": (2.2, 2.6),
        "o_10": (-0.2, 3.9), "o_9": (3.0, 3.9),
    }
    capB = (r"Scalability Test~B (iteration~2: $10$ Hasse edges, $19$ ground-truth relations, $100$ training comparisons): "
            r"ground-truth preorder (left) and the preorder recovered by the solver (right), drawn as Hasse-style diagrams "
            r"(an arrow $o\rightarrow o'$ means $o'\succeq o$). Solid arrows in the recovered preorder are relations implied by the "
            r"ground truth ($13$ of $19$ recovered); dotted gray arrows are ground-truth relations that were not recovered.")
    texB, gr, rr, right = build_figure("fig:testing_b_preorders", capB, d["ground_truth_edges"],
                                       d["recovered_edges"], pos,
                                       ("(a) Ground truth", "(b) Recovered"), width=4.8)
    open(os.path.join(BASE, "figures", "fig_testing_b_preorders.tex"), "w").write(texB)
    print("B GT reduction:", gr); print("B R  reduction:", rr); print("B right panel:", right)


if __name__ == "__main__":
    main()

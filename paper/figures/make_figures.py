#!/usr/bin/env python3
"""Render the four WTT-RSI schematics as page-sized vector PDFs.

Run `python make_figures.py all` with Matplotlib installed. Optional PNG
previews use the same page geometry as the PDFs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

HERE = Path(__file__).resolve().parent
INK = "#162334"
MUTED = "#425467"
RULE = "#a4b0bd"
COLORS = {
    "blue": ("#315f87", "#eaf2fa"),
    "teal": ("#246c65", "#e6f4f0"),
    "ochre": ("#83570d", "#fbf2dc"),
    "purple": ("#665184", "#f1ebf7"),
    "red": ("#993f43", "#f9e9e8"),
    "gray": ("#526175", "#eff2f6"),
}
KINDS = {
    "root": "blue",
    "task": "teal",
    "branch": "ochre",
    "step": "gray",
    "leaf": "red",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
    "text.color": INK,
})


def canvas(width, height):
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()
    return fig, ax


def label(ax, x, y, value, *, size=7, weight="normal", color=INK, align="left"):
    return ax.text(
        x, y, value, fontsize=size, fontweight=weight, color=color,
        ha=align, va="center", zorder=6, parse_math=True,
    )


def frame(ax, x, y, w, h, *, fill="white", edge=RULE, dashed=False):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=2.4",
        facecolor=fill, edgecolor=edge, linewidth=0.7,
        linestyle=(0, (3, 2)) if dashed else "-", zorder=1,
    ))


def panel(ax, x, y, w, h, title, theme, *, head=15, size=8):
    edge, fill = COLORS[theme]
    frame(ax, x, y, w, h, edge=edge)
    ax.add_patch(Rectangle(
        (x + 0.6, y + 0.6), w - 1.2, head - 0.6,
        facecolor=fill, edgecolor="none", zorder=2,
    ))
    line(ax, [(x, y + head), (x + w, y + head)], color=edge, width=0.55)
    label(ax, x + 6, y + head / 2 + 0.2, title, size=size, weight="bold", color=edge)


def line(ax, points, *, color=RULE, width=0.65, dashed=False, z=3):
    xs, ys = zip(*points)
    ax.plot(
        xs, ys, color=color, linewidth=width, solid_capstyle="round",
        linestyle=(0, (3, 2)) if dashed else "-", zorder=z,
    )


def arrow(ax, points, *, color=MUTED, dashed=False, width=0.85):
    if len(points) > 2:
        line(ax, points[:-1], color=color, width=width, dashed=dashed, z=4)
    ax.add_patch(FancyArrowPatch(
        points[-2], points[-1], arrowstyle="-|>", mutation_scale=6.0,
        linewidth=width, color=color, shrinkA=0, shrinkB=0,
        linestyle=(0, (3, 2)) if dashed else "-", zorder=4,
    ))


def node(ax, x, y, kind, *, radius=3.0, active=False):
    edge, fill = COLORS[KINDS[kind]]
    if kind == "task":
        shape = Rectangle((x - radius, y - radius), 2 * radius, 2 * radius)
    elif kind == "branch":
        shape = Polygon([(x, y - radius), (x + radius, y), (x, y + radius), (x - radius, y)])
    elif kind == "step":
        shape = FancyBboxPatch(
            (x - radius, y - radius), 2 * radius, 2 * radius,
            boxstyle="round,pad=0,rounding_size=1.3",
        )
    else:
        shape = Circle((x, y), radius)
    shape.set(facecolor=edge if active else fill, edgecolor=edge, linewidth=0.8, zorder=5)
    ax.add_patch(shape)


def tree(ax, nodes, edges, *, active=(), focus=None, radius=2.6):
    for parent, child in edges:
        p, q = nodes[parent], nodes[child]
        highlight = (parent, child) == focus
        line(ax, [(p[0], p[1]), (q[0], q[1])],
             color=COLORS["red"][0] if highlight else RULE,
             width=1.3 if highlight else 0.7)
    for name, (x, y, kind) in nodes.items():
        node(ax, x, y, kind, radius=radius, active=name in active)


def overview():
    """Compact five-stage pipeline (canvas 600x120 pt, fonts >=10.5pt)."""
    fig, ax = canvas(600, 120)
    stages = [
        (6, "Evidence lake", "blue", ["Versioned traces", "Gold / eval / ops"]),
        (125, "Task tree", "teal", ["Weighted leaves", "S / J / C types"]),
        (244, "GATES score", "ochre", ["Evidence, probes", "Veto, Shapley"]),
        (363, "RSI loop", "red", ["Deficit-driven", "Filter and grow"]),
        (482, "Policy update", "purple", ["Post-train on", "accepted data"]),
    ]
    bw, top, bh = 112, 4, 62
    boxes = []
    for x, title, theme, lines in stages:
        panel(ax, x, top, bw, bh, title, theme, head=21, size=11)
        for j, txt in enumerate(lines):
            label(ax, x + bw / 2, top + 34 + j * 16, txt, size=10.5, align="center")
        boxes.append((x, top, x + bw, top + bh))
    for x0 in (118, 237, 356, 475):
        arrow(ax, [(x0 + 0.5, top + 31), (x0 + 6.5, top + 31)], width=1.0)

    # Feedback loop from policy update back to evidence store (clean single horizontal run at y=85)
    fb = COLORS["purple"][0]
    ax.plot([538, 538], [top + bh, 85], color=fb, linestyle=(0, (3, 2)), linewidth=0.95, zorder=3)
    ax.plot([62, 62], [85, top + bh + 1], color=fb, linestyle=(0, (3, 2)), linewidth=0.95, zorder=3)
    arrow(ax, [(62, 86.5), (62, top + bh + 0.5)], color=fb, dashed=True, width=0.95)
    ax.plot([62, 538], [85, 85], color=fb, linestyle=(0, (3, 2)), linewidth=0.95, zorder=3)
    ax.text(300, 85, "Feedback: next round uses updated corpus, tree and policy",
            fontsize=10.5, color=fb, ha="center", va="center", zorder=7,
            bbox=dict(facecolor="white", edgecolor="none", pad=2.0))

    # Immutable holdout strip (full width, below feedback, never touched by loop arrows)
    frame(ax, 6, 100, 588, 16, edge=COLORS["gray"][0], fill=COLORS["gray"][1])
    label(ax, 300, 108, "Immutable holdout: reserved for final evaluation only",
          size=10.5, align="center", color=MUTED)

    # Automated geometry verification in data coordinates
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    def data_bbox(artist):
        bb = artist.get_window_extent(renderer=ren)
        (x0, y0), (x1, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    texts = [t for t in ax.texts]
    bbs = [data_bbox(t) for t in texts]
    # 1. panel texts (first 15: title + 2 lines per panel, 3 per panel) inside their boxes
    for idx, (x0, y0, x1, y1) in enumerate(boxes):
        for k in range(3):
            tb = bbs[idx * 3 + k]
            assert tb[0] >= x0 + 1.5 and tb[2] <= x1 - 1.5, f"text overflows panel {idx}: {texts[idx*3+k].get_text()} {tb} vs {x0,x1}"
            assert tb[1] >= y0 and tb[3] <= y1, f"text vertical overflow panel {idx}: {tb}"
    # 2. pairwise non-overlap for all text boxes
    for i in range(len(bbs)):
        for j in range(i + 1, len(bbs)):
            a, b = bbs[i], bbs[j]
            ox = min(a[2], b[2]) - max(a[0], b[0])
            oy = min(a[3], b[3]) - max(a[1], b[1])
            assert ox <= 0.5 or oy <= 0.5, f"text overlap: {texts[i].get_text()!r} and {texts[j].get_text()!r} (ox={ox:.1f}, oy={oy:.1f})"
    # 3. inside canvas
    for t, tb in zip(texts, bbs):
        assert tb[0] >= 0 and tb[2] <= 600 and tb[1] >= 0 and tb[3] <= 120, f"outside canvas: {t.get_text()} {tb}"
    return fig


def edit_icon(ax, x, y, operation):
    """Show the old and new local subtree; omitted descendants stay implicit."""
    old = {"p": (x, y - 4, "step"), "a": (x, y + 5, "leaf")}
    old_edges = [("p", "a")]
    xp = x + 28
    new = {"p": (xp, y - 5, "step")}
    edges = []
    if operation == "Ramify":
        new.update({
            "s": (xp, y + 1, "branch"), "a": (xp - 4, y + 9, "leaf"),
            "b": (xp + 4, y + 9, "leaf"),
        })
        edges = [("p", "s"), ("s", "a"), ("s", "b")]
    elif operation == "Insert-step":
        new.update({
            "a": (xp - 5, y + 2, "leaf"), "s": (xp + 5, y + 2, "step"),
            "b": (xp + 5, y + 9, "leaf"),
        })
        edges = [("p", "a"), ("p", "s"), ("s", "b")]
    elif operation == "Sprout":
        new.update({"a": (xp - 5, y + 5, "leaf"), "b": (xp + 5, y + 5, "leaf")})
        edges = [("p", "a"), ("p", "b")]
    elif operation == "Graft":
        old = {"p": (x, y - 4, "root"), "a": (x, y + 5, "task")}
        new = {
            "p": (xp, y - 5, "root"), "a": (xp - 5, y + 3, "task"),
            "s": (xp + 5, y + 3, "task"), "b": (xp + 5, y + 9, "branch"),
        }
        edges = [("p", "a"), ("p", "s"), ("s", "b")]
    elif operation == "Prune":
        old = {
            "p": (x, y - 5, "branch"), "a": (x - 5, y + 5, "leaf"),
            "b": (x + 5, y + 5, "leaf"),
        }
        old_edges = [("p", "a"), ("p", "b")]
        new = {"a": (xp, y, "leaf")}
    tree(ax, old, old_edges, radius=1.75)
    arrow(ax, [(x + 7, y), (xp - 8, y)], width=0.7)
    tree(ax, new, edges, radius=1.75)


def taxonomy_icon(ax, x, y, selected, lca):
    nodes = {
        "r": (x, y - 13, "root"),
        "t1": (x - 9, y - 4, "task"), "t2": (x + 9, y - 4, "task"),
        "a": (x - 14, y + 7, "leaf"), "b": (x - 5, y + 7, "leaf"),
        "c": (x + 5, y + 7, "leaf"), "d": (x + 14, y + 7, "leaf"),
    }
    tree(ax, nodes, [("r", "t1"), ("r", "t2"), ("t1", "a"), ("t1", "b"),
                     ("t2", "c"), ("t2", "d")], active=selected, radius=2.15)
    lx, ly, _ = nodes[lca]
    ax.add_patch(Circle((lx, ly), 4.35, facecolor="none", edgecolor=INK,
                        linewidth=0.7, linestyle=(0, (2, 1.4)), zorder=5))


def world_tree():
    fig, ax = canvas(370, 169)
    panel(ax, 4, 4, 106, 161, "(a) Typed seed path", "teal")
    panel(ax, 116, 4, 128, 161, "(b) Local growth edits", "ochre")
    panel(ax, 250, 4, 116, 161, "(c) Template classes", "blue")

    nodes = {
        "r": (58, 30, "root"), "t": (58, 46, "task"), "b": (58, 62, "branch"),
        "s1": (58, 78, "step"), "a": (33, 94, "leaf"), "s2": (58, 94, "step"),
        "l": (58, 110, "leaf"),
    }
    tree(ax, nodes, [("r", "t"), ("t", "b"), ("b", "s1"), ("s1", "a"),
                     ("s1", "s2"), ("s2", "l")], active=["l"])
    for depth in range(6):
        label(ax, 13, 30 + 16 * depth, str(depth), color=MUTED)
    for key, text in [("r", "Root"), ("t", "Task"), ("b", "Branch"),
                      ("s1", "Step 1"), ("s2", "Step 2"), ("l", "Leaf")]:
        _, y, _ = nodes[key]
        label(ax, 66, y, text)
    label(ax, 40, 98, r"$\ell_1$", size=9.5)
    line(ax, [(10, 122), (104, 122)])
    label(ax, 57, 134, r"$W(\ell)=\prod_{v\in P(\ell)} w_v$", size=10.2, align="center")
    label(ax, 57, 152, "Five edges to deepest leaf", align="center", color=MUTED)

    for index, (name, trigger) in enumerate([
        ("Ramify", "Judge dispersion"),
        ("Insert-step", "Recurring sub-goal"),
        ("Sprout", "Uncovered entity"),
        ("Graft", "Deficit across tasks"),
        ("Prune", "Low-mass inactivity"),
    ]):
        y = 32 + 23.2 * index
        edit_icon(ax, 127, y, name)
        label(ax, 169, y - 4, name, weight="bold")
        label(ax, 169, y + 6, trigger, color=MUTED)
        line(ax, [(122, y + 13), (238, y + 13)])
    label(ax, 180, 153, "Check (I1)–(I5) before commit", align="center", color=MUTED)

    for index, (title, desc, selected, lca) in enumerate([
        ("S · Short", "One leaf", {"a"}, "a"),
        ("J · Joint", "One task", {"a", "b"}, "t1"),
        ("C · Complex", "Across tasks", {"a", "d"}, "r"),
    ]):
        y = 35 + 36.2 * index
        taxonomy_icon(ax, 273, y, selected, lca)
        label(ax, 294, y - 3, title, weight="bold")
        label(ax, 294, y + 8, desc, color=MUTED)
        line(ax, [(256, y + 17.5), (360, y + 17.5)])
    label(ax, 308, 132, "Filled leaves are exercised", align="center", color=MUTED)
    label(ax, 308, 143, "Dashed ring is their LCA", align="center", color=MUTED)
    label(ax, 308, 154, "Intermediate nodes omitted", align="center", color=MUTED)
    return fig


def gates():
    fig, ax = canvas(356, 164)
    panel(ax, 4, 4, 167, 59, "E · Conservative evidence", "blue")
    panel(ax, 185, 4, 167, 59, "A · Budgeted adversary", "ochre")
    label(ax, 11, 27, "Repeat judgments for each leaf")
    label(ax, 11, 44, r"$s^{\mathrm{E}}_\ell=\max\{0,\bar{s}_\ell-\beta\hat{\sigma}_\ell\}$", size=11)
    label(ax, 192, 31, r"$c(\delta)=\sum_{\ell\in A(\delta)}\pi_\tau(\ell)$", size=10.5)
    label(ax, 192, 50, r"$s^{\mathrm{A}}_\ell=\min_{q\in\mathcal{Q}_B}\;\mathbb{E}_q[s_\ell(\delta)]$", size=12.6)

    arrow(ax, [(87.5, 63), (87.5, 68)])
    arrow(ax, [(268.5, 63), (268.5, 68)])
    panel(ax, 4, 68, 348, 34, "TW · Tree-weighted aggregation", "teal")
    label(ax, 12, 92, r"$s_\ell=(1-\lambda)s^{\mathrm{E}}_\ell+\lambda s^{\mathrm{A}}_\ell$",
          size=10.1)
    label(ax, 174, 93.5, r"$S=\sum_\ell\pi_\tau(\ell)s_\ell$", size=10.1)
    label(ax, 250, 92, "Pass scores and shares", color=MUTED, size=7.1)

    for x in [57.5, 178, 298.5]:
        arrow(ax, [(x, 102), (x, 114)])

    panel(ax, 4, 114, 107, 46, "S · Segment credit", "purple")
    label(ax, 11, 135, "Shapley over segments")
    label(ax, 11, 148.5, r"$\sum_i\varphi_i=S$", size=10)

    panel(ax, 124.5, 114, 107, 46, "G · Critical-node veto", "red")
    label(ax, 131.5, 135, r"Critical mean $<\theta$")
    label(ax, 131.5, 148.5, r"$G$ and $S^{\mathrm{G}}\leq S$", size=10)

    panel(ax, 245, 114, 107, 46, "Entity attribution", "gray")
    label(ax, 252, 135, "Split raw leaf deficits")
    label(ax, 252, 148.5, r"$\sum_e A(e)=1-S$", size=10)
    return fig


def loop():
    fig, ax = canvas(216, 174)
    x, w = 15, 197
    frame(ax, x, 4, w, 18, edge=COLORS["gray"][0], fill=COLORS["gray"][1])
    label(ax, x + 6, 13, "Round state", weight="bold")
    label(ax, x + 65, 13, r"$\mathcal{D}_t$  ·  $T_t$  ·  $\theta_t$", size=9.8)
    rows = [
        ("1  Discovery", "blue", "Rank leaf and entity deficits", "Sample the learnability frontier"),
        ("2  Synthesis", "teal", "Instantiate S, J, C and probes", "Propose growth edits"),
        ("3  Validation", "ochre", "Require gate, quantile, novelty", "Reject candidates that fail"),
        ("4  Integration", "purple", "Persist accepted data and retrain", "Check edits before atomic commit"),
    ]
    for index, (title, theme, first, second) in enumerate(rows):
        y = 27 + 28 * index
        col, fill = COLORS[theme]
        frame(ax, x, y, w, 23, edge=col)
        ax.add_patch(Rectangle((x + 0.5, y + 0.5), 64.5, 22, facecolor=fill,
                               edgecolor="none", zorder=2))
        line(ax, [(x + 65, y), (x + 65, y + 23)], color=col, width=0.55)
        label(ax, x + 5, y + 11.5, title, size=7.5, weight="bold", color=col)
        label(ax, x + 71, y + 7.2, first)
        label(ax, x + 71, y + 16.5, second, color=MUTED)
        arrow(ax, [(x + w / 2, y - 5), (x + w / 2, y)], width=0.7)

    frame(ax, x, 139, w, 12, edge=COLORS["purple"][0], fill=COLORS["purple"][1])
    arrow(ax, [(x + w / 2, 134), (x + w / 2, 139)], width=0.7)
    label(ax, x + w / 2, 145, "Next version of the corpus, tree and policy",
          align="center", color=COLORS["purple"][0])
    arrow(ax, [(x, 145), (6, 145), (6, 13), (x, 13)],
          color=COLORS["purple"][0], dashed=True)
    frame(ax, x, 157, w, 13, dashed=True)
    label(ax, x + w / 2, 163.5, "Fixed holdout · excluded from round updates",
          align="center", color=MUTED)
    return fig


FIGURES = {
    "1": ("fig1_overview", overview),
    "2": ("fig2_tree", world_tree),
    "3": ("fig3_gates", gates),
    "4": ("fig4_loop", loop),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", choices=[*FIGURES, "all"], nargs="?", default="all")
    parser.add_argument("--preview-dir", type=Path, help="Also save 240 dpi PNGs here")
    args = parser.parse_args()
    if args.preview_dir:
        args.preview_dir.mkdir(parents=True, exist_ok=True)
    figures = FIGURES.values() if args.figure == "all" else [FIGURES[args.figure]]
    for name, draw in figures:
        fig = draw()
        fig.savefig(HERE / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
        if args.preview_dir:
            fig.savefig(args.preview_dir / f"{name}.png", dpi=240)
        plt.close(fig)


if __name__ == "__main__":
    main()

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
    "blue": ("#305b85", "#e4effa"),
    "teal": ("#27695d", "#e1f1eb"),
    "ochre": ("#835815", "#faedd0"),
    "purple": ("#63477f", "#efe6f9"),
    "red": ("#994246", "#f7e4e2"),
    "gray": ("#4c5b71", "#edf1f6"),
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


def blend(color, whiteness):
    rgb = matplotlib.colors.to_rgb(color)
    return tuple(value + (1 - value) * whiteness for value in rgb)


def panel(ax, x, y, w, h, title, theme, *, head=15, size=8, align="left"):
    edge, fill = COLORS[theme]
    frame(ax, x, y, w, h, fill=blend(fill, 0.48), edge=edge)
    ax.add_patch(Rectangle(
        (x + 0.55, y + 0.55), w - 1.1, head - 0.55,
        facecolor=fill, edgecolor="none", zorder=2,
    ))
    line(ax, [(x, y + head), (x + w, y + head)], color=edge, width=0.55)
    text_x = x + w / 2 if align == "center" else x + 6
    label(ax, text_x, y + head / 2 + 0.2, title, size=size,
          weight="bold", color=edge, align=align)


def assert_text_geometry(fig, ax):
    """Require all painted labels to fit the figure's native canvas."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = ax.get_window_extent(renderer=renderer)
    labels = [(artist, artist.get_window_extent(renderer=renderer)) for artist in ax.texts]
    for artist, bb in labels:
        if not (bounds.x0 - 0.5 <= bb.x0 <= bb.x1 <= bounds.x1 + 0.5
                and bounds.y0 - 0.5 <= bb.y0 <= bb.y1 <= bounds.y1 + 0.5):
            raise ValueError(f"label outside figure canvas: {artist.get_text()}")
    for i, (artist, first) in enumerate(labels):
        for other, second in labels[i + 1:]:
            if (min(first.x1, second.x1) - max(first.x0, second.x0) > 1
                    and min(first.y1, second.y1) - max(first.y0, second.y0) > 1):
                raise ValueError(f"overlapping labels: {artist.get_text()} / {other.get_text()}")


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


def glyph(ax, kind, x, y, color, scale=1.0):
    """Small vector marks for inputs, tree structure and algorithm operations."""
    def stroke(points):
        line(ax, [(x + a * scale, y + b * scale) for a, b in points], color=color, width=.8)

    def dot(a, b):
        ax.add_patch(Circle((x+a*scale, y+b*scale), 1.1*scale, edgecolor=color,
                            facecolor="white", linewidth=.75, zorder=5))

    if kind == "trace":
        stroke([(-4, -4), (1, -4), (4, -1), (4, 4), (-4, 4), (-4, -4)])
        stroke([(1, -4), (1, -1), (4, -1)])
        stroke([(-2, 0), (0, 0)])
        stroke([(-2, 2), (2, 2)])
    elif kind == "tree":
        stroke([(0, -3), (0, 0), (-4, 0), (-4, 3)])
        stroke([(0, 0), (4, 0), (4, 3)])
        for a, b in ((0, -3), (-4, 3), (4, 3)):
            dot(a, b)
    elif kind == "score":
        stroke([(-5, 3), (-5, -3), (5, -3), (5, 3), (-5, 3)])
        stroke([(-4, 1), (-2, 1), (0, -1), (2, 1), (4, 0)])
    elif kind == "filter":
        stroke([(-5, -3), (5, -3), (1, 1), (1, 4), (-1, 4), (-1, 1), (-5, -3)])
    elif kind == "update":
        stroke([(-5, 3), (-2, 1), (0, 2), (4, -3)])
        stroke([(1, -3), (4, -3), (4, 0)])
    elif kind == "shield":
        stroke([(-4, -3), (0, -4), (4, -3), (4, 1), (0, 4), (-4, 1), (-4, -3)])
        stroke([(-2, 0), (0, 2), (2, -1)])


def overview():
    fig, ax = canvas(600, 120)
    panel(ax, 5, 4, 590, 80, "Tool-using agent: adaptive training and measurement", "blue", head=16, size=11)
    stages = [
        ("Agent rollouts", "blue", "Policy + tool calls", "Log versioned traces"),
        ("World-task tree", "teal", "Map exercised leaves", "Assign path shares"),
        ("GATES score", "ochre", "Evidence and probes", "Veto and Shapley"),
        ("Curriculum", "red", "Synthesize from deficits", "Gate · Quantile · Novelty"),
        ("Policy update", "purple", "Train on admitted S", "Candidate checkpoint"),
    ]
    for index, (title, theme, first, second) in enumerate(stages):
        x = 12 + 116 * index
        panel(ax, x, 25, 109, 49, title, theme, head=17, size=9.5, align="center")
        glyph(ax, ("trace", "tree", "score", "filter", "update")[index],
              x + 54.5, 48, COLORS[theme][0], .93)
        label(ax, x + 54.5, 58, first, size=8.75, align="center")
        label(ax, x + 54.5, 69, second, size=8.3, align="center", color=MUTED)
        if index < len(stages) - 1:
            arrow(ax, [(x + 109, 50), (x + 116, 50)], width=1.02)
    feedback = COLORS["purple"][0]
    arrow(ax, [(516, 74), (516, 91), (67, 91), (67, 74)],
          color=feedback, dashed=True, width=1.05)
    ax.text(290, 91, "Next round uses the accepted tree and policy",
            fontsize=8.75, color=feedback, ha="center", va="center", zorder=7,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.25))
    edge, fill = COLORS["gray"]
    frame(ax, 5, 101, 590, 15, fill=fill, edge=edge)
    glyph(ax, "shield", 17, 108.5, edge)
    label(ax, 27, 108.5, "RSI evaluation", size=9, weight="bold", color=edge)
    label(ax, 131, 108.5, "Score calibration", size=8.75)
    label(ax, 251, 108.5, "Target gain and retention", size=8.75)
    label(ax, 424, 108.5, "Sealed outcome panel", size=8.75)
    for left, right in ((216, 241), (379, 414)):
        arrow(ax, [(left, 108.5), (right, 108.5)], color=edge, width=1)
    arrow(ax, [(571, 74), (571, 101)], color=edge, width=0.85)
    label(ax, 564, 91, r"$\mathcal{P}_{t+1}$", size=9.5, align="right", color=edge)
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
    panel(ax, 4, 4, 106, 161, "(a) Task path", "teal", head=16, size=8.4)
    panel(ax, 116, 4, 128, 161, "(b) Typed tree edits", "ochre", head=16, size=8.4)
    panel(ax, 250, 4, 116, 161, "(c) Composition", "blue", head=16, size=8.4)

    nodes = {
        "r": (53, 31, "root"), "t": (53, 47, "task"), "b": (53, 63, "branch"),
        "s1": (53, 79, "step"), "a": (29, 95, "leaf"), "s2": (53, 95, "step"),
        "l": (53, 111, "leaf"),
    }
    frame(ax, 10, 24, 94, 98, edge=blend(COLORS["teal"][0], 0.5))
    tree(ax, nodes, [("r", "t"), ("t", "b"), ("b", "s1"), ("s1", "a"),
                     ("s1", "s2"), ("s2", "l")], active=["l"], radius=3.05)
    for depth in range(6):
        label(ax, 16, 31 + 16 * depth, str(depth), size=7.1, color=MUTED)
    for key, word in [("r", "Root"), ("t", "Task"), ("b", "Branch"),
                      ("s1", "Step 1"), ("s2", "Step 2"), ("l", "Leaf")]:
        _, y, _ = nodes[key]
        label(ax, 64, y, word, size=7.6)
    label(ax, 36, 98, r"$\ell_1$", size=8.8)
    frame(ax, 10, 126, 94, 34, fill=COLORS["teal"][1], edge=COLORS["teal"][0])
    label(ax, 57, 132.5, "Path weight", size=7.2, weight="bold", align="center")
    label(ax, 57, 151, r"$W(\ell)=\prod_{v\in P(\ell)} w_v$",
          size=10, align="center")

    for index, (name, trigger) in enumerate([
        ("Ramify", "Judge dispersion"),
        ("Insert-step", "Recurring sub-goal"),
        ("Sprout", "Uncovered entity"),
        ("Graft", "Deficit across tasks"),
        ("Prune", "Inactive low mass"),
    ]):
        y = 33 + 23.2 * index
        frame(ax, 121, y - 10.5, 118, 21.6, edge=blend(COLORS["ochre"][0], 0.55))
        edit_icon(ax, 131, y, name)
        label(ax, 171, y - 4.9, name, size=7.4, weight="bold")
        label(ax, 171, y + 5, trigger, size=6.75, color=MUTED)
    label(ax, 180, 154, "Check (I1)–(I5), then commit", size=7.25,
          align="center", color=COLORS["ochre"][0])

    for index, (title, desc, selected, lca) in enumerate([
        ("S · Single", "One leaf", {"a"}, "a"),
        ("J · Joint", "LCA below root", {"a", "b"}, "t1"),
        ("C · Cross-branch", "LCA at root", {"a", "d"}, "r"),
    ]):
        y = 40 + 34.9 * index
        frame(ax, 255, y - 15, 106, 30, edge=blend(COLORS["blue"][0], 0.55))
        taxonomy_icon(ax, 275, y + 2.5, selected, lca)
        label(ax, 296, y - 4, title, size=7.45, weight="bold")
        label(ax, 296, y + 7, desc, size=6.95, color=MUTED)
    label(ax, 308, 132, "Filled leaf = exercised", size=7.1, align="center", color=MUTED)
    label(ax, 308, 143, "Dashed ring = LCA", size=7.1, align="center", color=MUTED)
    label(ax, 308, 154, "Middle nodes hidden", size=7.1, align="center", color=MUTED)
    return fig


def gates():
    fig, ax = canvas(356, 164)
    panel(ax, 4, 4, 167, 53, "Rubric judge · Clean evidence", "blue", head=15, size=8.65)
    panel(ax, 185, 4, 167, 53, "Probe replay · Budgeted LP", "ochre", head=15, size=8.65)
    glyph(ax, "trace", 16, 28.5, COLORS["blue"][0])
    label(ax, 26, 28.5, r"$K$ judgments per rubric leaf", size=7.65)
    frame(ax, 11, 36.5, 153, 16, fill="white", edge=blend(COLORS["blue"][0], 0.55))
    label(ax, 87.5, 44.5, r"$s^{\mathrm{E}}_\ell=\max\{0,\bar{s}_\ell-\beta\hat{\sigma}_\ell\}$",
          size=10.8, align="center")
    glyph(ax, "filter", 198, 29, COLORS["ochre"][0])
    label(ax, 268.5, 29, r"$c(\delta)=\sum_{\ell\in A(\delta)}\pi_\tau(\ell)$",
          size=9.1, align="center")
    frame(ax, 192, 38.5, 153, 16, fill="white", edge=blend(COLORS["ochre"][0], 0.55))
    label(ax, 268.5, 46.5, r"$s^{\mathrm{A}}_\ell=\min\{\mathbb{E}_q[s(\ell,\tau\oplus\delta)] : q\in\mathcal{Q}_B\}$",
          size=9.8, align="center")

    for x in (87.5, 268.5):
        arrow(ax, [(x, 57), (x, 65)], width=1.04)
    panel(ax, 4, 65, 348, 41, "Trajectory score · Mix and weight leaves",
          "teal", head=14, size=8.25)
    frame(ax, 11, 84, 162, 15.5, fill="white", edge=blend(COLORS["teal"][0], 0.6))
    frame(ax, 184, 81.5, 161, 20.5, fill="white", edge=blend(COLORS["teal"][0], 0.6))
    label(ax, 92, 91.5, r"$s_\ell=(1-\lambda)s^{\mathrm{E}}_\ell+\lambda s^{\mathrm{A}}_\ell$",
          size=10.5, align="center")
    label(ax, 264.5, 91.5, r"$S=\sum_\ell \pi_\tau(\ell)s_\ell$", size=10.5, align="center")

    for x in (57.5, 178, 298.5):
        arrow(ax, [(x, 106), (x, 114.5)], width=1)
    panel(ax, 4, 115, 107, 45, "S · Segment credit", "purple", head=14, size=8.2)
    panel(ax, 124.5, 115, 107, 45, "G · Critical-node veto", "red", head=14, size=8.2)
    panel(ax, 245, 115, 107, 45, "Entity attribution", "gray", head=14, size=8.2)
    label(ax, 57.5, 136, "Shapley over segments", size=7.5, align="center")
    label(ax, 57.5, 150, r"$\sum_i\varphi_i=S$", size=10.5, align="center")
    glyph(ax, "shield", 138, 137, COLORS["red"][0], .8)
    label(ax, 183, 136, r"Active critical $u_v<\theta$", size=7.5, align="center")
    label(ax, 178, 150, r"$G,\ S^{\mathrm{G}}\leq S$", size=10.5, align="center")
    label(ax, 298.5, 136, "Partition raw deficits", size=7.5, align="center")
    label(ax, 298.5, 150, r"$\sum_e A(e)=1-S$", size=10.5, align="center")
    return fig


def loop():
    fig, ax = canvas(216, 174)
    x, w = 15, 197
    frame(ax, x, 4, w, 17.5, edge=COLORS["gray"][0], fill=COLORS["gray"][1])
    label(ax, x + 6, 12.5, "Round state", size=7.9, weight="bold")
    label(ax, 164, 12.5, r"$\mathcal{D}_t,\ T_t,\ \mathcal{P}_t$", size=9.8, align="center")
    rows = [
        ("1  Discover", "blue", "Rank leaf and entity deficits", "Sample the learnability frontier"),
        ("2  Synthesize", "teal", "Instantiate S, J, C and probes", "Propose growth edits"),
        ("3  Validate", "ochre", "Apply gate, quantile and novelty", "Log all candidates"),
        ("4  Integrate", "purple", "S to train; J/C to validation", "Reweight and commit valid edits"),
    ]
    for index, (title, theme, first, second) in enumerate(rows):
        y = 26 + 28 * index
        edge, fill = COLORS[theme]
        frame(ax, x, y, w, 22, fill=blend(fill, 0.48), edge=edge)
        ax.add_patch(Rectangle((x + 0.5, y + 0.5), 66.5, 21, facecolor=fill,
                               edgecolor="none", zorder=2))
        line(ax, [(x + 67, y), (x + 67, y + 22)], color=edge, width=0.6)
        glyph(ax, ("score", "tree", "filter", "update")[index], x + 55, y + 11, edge, .72)
        label(ax, x + 5.3, y + 11, title, size=7.65, weight="bold", color=edge)
        label(ax, x + 71, y + 6.6, first, size=7.25)
        label(ax, x + 71, y + 15.1, second, size=7.15, color=MUTED)
        arrow(ax, [(x + w / 2, y - 5), (x + w / 2, y)], width=0.85)

    edge, fill = COLORS["purple"]
    frame(ax, x, 138, w, 13.5, edge=edge, fill=fill)
    arrow(ax, [(x + w / 2, 132), (x + w / 2, 138)], width=0.85)
    label(ax, x + 6, 144.75, "Updated state", size=7.65, weight="bold", color=edge)
    label(ax, 164, 144.75, r"$\mathcal{D}_{t+1},\ T_{t+1},\ \mathcal{P}_{t+1}$",
          size=9.3, align="center", color=edge)
    arrow(ax, [(x, 144.75), (6, 144.75), (6, 12.5), (x, 12.5)],
          color=edge, dashed=True, width=0.95)
    frame(ax, x, 157, w, 13, fill=COLORS["gray"][1], edge=COLORS["gray"][0], dashed=True)
    glyph(ax, "shield", x + 12, 163.5, COLORS["gray"][0], .87)
    label(ax, x + w / 2 + 5, 163.5, "Sealed holdout · outcome verification",
          size=7.4, align="center", color=MUTED)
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
        assert_text_geometry(fig, fig.axes[0])
        fig.savefig(HERE / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
        if args.preview_dir:
            fig.savefig(args.preview_dir / f"{name}.png", dpi=240)
        plt.close(fig)


if __name__ == "__main__":
    main()

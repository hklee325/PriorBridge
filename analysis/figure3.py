"""Plot training priors, validation adjacencies and directed edge activity."""

import csv

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from .figure_style import LABELS, ROOT, SEEDS, arguments, canvas, export, heatmap_stops, rgb

INK = rgb("ink")
GRAY = rgb("gray")
FAINT = rgb("faint")
BLUE = rgb("blue")
TEAL = rgb("teal")
ORANGE = rgb("orange")
CLIPPED = rgb("clipped")
PALETTE = LinearSegmentedColormap.from_list("weights", heatmap_stops(), N=512)
SHORT = ["Crack", "Spall.", "Effl.", "Bars", "Corr.", "Bkg."]
VALIDATION_PATCHES = 616


def load(root=ROOT):
    """Aggregate off-diagonal counts across patches and selected checkpoints."""
    with (root / "results" / "task_b_gate_summary.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        gate_rows = list(csv.DictReader(f))
    with (root / "results" / "phase2a_all_edges_5seed_summary.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f))
    if [int(r["seed"]) for r in gate_rows] != SEEDS or len(rows) != 36:
        raise ValueError("Expected five ordered seeds and a 6 by 6 edge summary")
    gates = {r["seed"]: float(r["best_alpha_tanh"]) for r in gate_rows}
    if any(not -1 <= x <= 1 for x in gates.values()):
        raise ValueError("Invalid bounded gate")
    for k, row in enumerate(rows):
        i, j = divmod(k, 6)
        if (row["row_i_target_node"], row["col_j_source_node"]) != (
            LABELS[i].replace(" ", ""),
            LABELS[j].replace(" ", ""),
        ):
            raise ValueError("The edge rows must use target-by-source label order")

    def m(col):
        return np.array([float(e[col]) for e in rows]).reshape(6, 6)

    off = ~np.eye(6, dtype=bool)
    prior, stat, mean = map(m, ["P_off", "A_static", "A_mean_5seed"])
    np.testing.assert_array_equal(np.diag(prior), np.zeros(6))
    np.testing.assert_allclose(
        stat, (prior + np.eye(6)) / (1 + prior.sum(axis=1, keepdims=True)), atol=2e-6
    )
    np.testing.assert_allclose(mean.sum(1), np.ones(6), atol=2e-6)
    n = VALIDATION_PATCHES * len(gates)
    # Six decimals in the CSV suffice to identify integer counts out of 3,080.
    positive = m("U_pos_frac_5seed")
    counts = np.rint(positive * n)
    if not np.all((positive >= 0) & (positive <= 1)):
        raise ValueError("Invalid edge activation fraction")
    np.testing.assert_array_equal(counts[off], np.rint((1 - m("U_clipped_frac_5seed")) * n)[off])
    R = m("R_mean_5seed")
    sd = m("A_std_within_seed_mean")
    # Show the six triad directions, then pool remaining edges by prior status.
    triad = [(1, 3), (1, 4), (3, 1), (3, 4), (4, 1), (4, 3)]
    other = [ij for ij in zip(*np.where(off & (prior > 0))) if ij not in triad]
    bg = list(zip(*np.where(off & (prior == 0))))
    if len(other) != 14 or len(bg) != 10 or any(5 not in edge for edge in bg):
        raise ValueError("Unexpected off-diagonal support")
    groups = [(SHORT[i] + " ← " + SHORT[j], [(i, j)]) for i, j in triad]
    groups += [("Other (14)", other), ("Bkg. (10)", bg)]
    stats = []
    for name, edges in groups:
        idx = tuple(zip(*edges))
        stats.append((name, counts[idx].sum() / (len(edges) * n), R[idx].mean(), sd[idx].mean()))

    return gates, (prior, stat, mean), stats


def txt(ax, x, y, s, sz=8.2, c=INK, b=False, ha="center", **kw):
    return ax.text(
        x,
        y,
        s,
        fontsize=sz,
        ha=ha,
        va="center",
        weight="bold" if b else "normal",
        color=c,
        zorder=5,
        **kw,
    )


def line(ax, x, y, x2, y2, c=FAINT, lw=0.55):
    ax.plot([x, x2], [y, y2], c=c, lw=lw, zorder=4)


def rect(ax, x, y, w, h, fc, ec="none", lw=0):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2))


def head(ax, x, y, title, sub):
    txt(ax, x, y + 6, title, 9.6, b=True, ha="left")
    txt(ax, x, y + 18.2, sub, 8.15, GRAY, ha="left")


CW, CH = 25.2, 24.2


def heatmap(ax, ox, oy, k, M, labels):
    tx = ox + 54.1
    ty = oy + 39.5
    titles = [
        "(a)  Empirical prior",
        "(b)  Static-only adjacency",
        "(c)  Mean PriorBridge adjacency",
    ]
    subtitles = [
        "6,481 training patches · diagonal set to zero",
        "Fixed prior plus identity, normalized by row",
        "616 validation patches × 5 checkpoints",
    ]
    head(ax, ox, oy, titles[k], subtitles[k])
    txt(ax, tx - 5, ty - 7.4, "i ← j", 8.35, GRAY, b=False, ha="right", style="italic")
    for j, s in enumerate(SHORT):
        txt(ax, tx + CW * (j + 0.5), ty - 7.4, s, 8.1, GRAY)
    # Bold text marks the largest positive weight in each row.
    for i, label in enumerate(labels):
        yy = ty + i * CH
        txt(ax, tx - 4.9, yy + CH / 2, label, 8.1, INK, False, "right")
        for j, v in enumerate(M[i]):
            xx = tx + CW * j
            if k == 0 and i == j:
                rect(ax, xx, yy, CW, CH, rgb("diagonal"))
                line(ax, xx + 1, yy + CH - 1, xx + 9, yy + CH - 8.6, rgb("hatch"), 0.6)
                line(ax, xx + CW - 9, yy + 8.6, xx + CW - 1, yy + 1, rgb("hatch"), 0.6)
                txt(ax, xx + CW / 2, yy + CH / 2, "0", 8.2, GRAY)
            else:
                rect(ax, xx, yy, CW, CH, PALETTE(float(v)))
                cell = "0" if v == 0 else ("<.001" if v < 0.001 else f"{v:.3f}")
                txt(
                    ax,
                    xx + CW / 2,
                    yy + CH / 2,
                    cell,
                    8.05,
                    "white" if v > 0.51 else rgb("annotation"),
                    v > 0 and v == max(M[i]),
                )
    for i in range(1, 6):
        line(ax, tx + CW * i, ty, tx + CW * i, ty + 6 * CH, "white", 0.8)
        line(ax, tx, ty + CH * i, tx + CW * 6, ty + CH * i, "white", 0.8)
    rect(ax, tx, ty, CW * 6, CH * 6, "none", rgb("outline"), 0.5)


def colorbar(ax, x, y, h):
    # Small overlapping vector strips avoid white seams in PDF viewers.
    for i in range(256):
        rect(
            ax,
            x,
            y + h * i / 256,
            7.5,
            min(h / 256 + 0.93, h - h * i / 256),
            PALETTE(1 - i / 255),
        )
    rect(ax, x, y, 7.5, h, "none", rgb("outline"), 0.45)
    for t in (0, 0.25, 0.5, 0.75, 1):
        yy = y + (1 - t) * h
        line(ax, x + 7.5, yy, x + 10, yy, GRAY, 0.6)
        txt(ax, x + 12.3, yy, "%.2f" % t, 8.0, INK, ha="left")
    txt(ax, x + 13, y - 9.4, "Scale", 8.1, GRAY, True)


def activity(ax, ox, oy, st, gates):
    xbar = ox + 55
    width = 81
    txt(ax, ox, oy + 6, "(d)  Directed edge activity", 9.6, b=True, ha="left")
    for offset, name, fc, ec in [(0, "Active", TEAL, TEAL), (42, "Clipped", CLIPPED, ORANGE)]:
        rect(ax, ox + offset, oy + 15.4, 8, 5.5, fc, ec, 0.35)
        txt(ax, ox + offset + 11, oy + 18.2, name, 8.1, GRAY, ha="left")
    txt(ax, ox + 93, oy + 18.2, "3,080 validation observations per edge", 8.1, GRAY, ha="left")
    xt = ox + 172.3
    xr = ox + 208.5
    xs = ox + 239.2
    ty = oy + 32.2
    txt(ax, xbar - 24, ty, "i ← j", 8.35, GRAY, style="italic")
    for v in (0, 0.5, 1):
        x = xbar + v * width
        txt(ax, x, ty, f"{v * 100:.0f}%", 7.8, GRAY, ha={0: "left", 0.5: "center", 1: "right"}[v])
        if v == 0.5:
            line(ax, x, ty + 6, x, ty + 99.4, rgb("midpoint"), 0.45)
    txt(ax, xt, ty, "Active", 8.1, GRAY, True, "right")
    txt(ax, xr, ty, "Mean R", 8.1, GRAY, True, "right")
    txt(ax, xs, ty, "SD(A)", 8.1, GRAY, True, "right")
    line(ax, ox, ty + 5.7, xs, ty + 5.7)
    for i, (s, p, r, sd) in enumerate(st):
        y = ty + 11.8 + i * 11.45 + (3 if i > 5 else 0)
        txt(ax, xbar - 5, y, s, 8.05, INK, ha="right")
        rect(ax, xbar, y - 3.6, width * p, 7.2, TEAL)
        if p < 1:
            rect(ax, xbar + width * p, y - 3.6, width * (1 - p), 7.2, CLIPPED)
            rect(
                ax,
                xbar + width * p + 0.12,
                y - 3.48,
                width * (1 - p) - 0.24,
                6.96,
                "none",
                ORANGE,
                0.24,
            )
        txt(ax, xt, y, "%.2f%%" % (100 * p), 8.1, INK, i < 6, "right")
        txt(ax, xr, y, f"{r:.3f}".replace("-", "−"), 8.1, INK, False, "right")
        txt(ax, xs, y, f"{sd:.3f}", 8.1, INK, False, "right")
    line(ax, ox, ty + 76.3, xs, ty + 76.3, rgb("separator"), 0.65)
    # The signs are equivalent after reparameterization. No color encodes gate sign.
    y = oy + 144.0
    line(ax, ox, y, xs, y, rgb("gate_rule"), 0.65)
    txt(ax, ox, y + 10.2, "Gate at checkpoint selection", 8.3, INK, True, "left")
    gabs = np.abs(list(gates.values()))
    txt(
        ax,
        xs,
        y + 10.2,
        r"Mean |α| = %.3f ± %.3f" % (gabs.mean(), gabs.std(ddof=1)),
        8.1,
        GRAY,
        False,
        "right",
    )
    rect(ax, ox, y + 18, xs - ox, 22.8, rgb("gate_fill"))
    txt(ax, ox + 4, y + 23.7, "Seed", 8.0, GRAY, True, "left")
    txt(ax, ox + 4, y + 34.3, "Gate α", 8.0, INK, True, "left")
    for j, (seed, a) in enumerate(gates.items()):
        xx = ox + 34.5 + 40.8 * (j + 0.5)
        txt(ax, xx, y + 23.7, seed, 8.05, GRAY)
        txt(ax, xx, y + 34.3, ("%+.4f" % a).replace("-", "−"), 8.1, INK, True)


def draw():
    gates, m, st = load()
    fig, ax = canvas(394)
    rc, hr = 228.0, 207.2
    heatmap(ax, 1.4, 1, 0, m[0], LABELS)
    heatmap(ax, rc, 1, 1, m[1], LABELS)
    heatmap(ax, 1.4, hr, 2, m[2], LABELS)
    colorbar(ax, 440, 40.5, 6 * CH)
    activity(ax, rc, hr, st, gates)
    return fig


def main(argv=None):
    export(arguments(__doc__, argv), 3, "Relations and edge activity on CODEBRIM", draw)


if __name__ == "__main__":
    main()

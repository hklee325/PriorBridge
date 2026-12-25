"""Plot frozen and independent comparisons from manuscript-precision tables."""

from math import isclose, sqrt
from statistics import mean, stdev

from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path

from .figure_style import LABELS, SEEDS, WIDTH_PT as W, arguments, canvas, export, rgb

SPLITS = ["Validation", "Test"]
MODELS = ["LSR", "PriorBridge"]
CONTRASTS = ["A − C", "A − B", "B − C", "A − D", "C − D"]

INK = rgb("ink")
BODY = rgb("body")
AXIS = rgb("axis")
VAL = rgb("val")
TEST = rgb("test")
BLUE = rgb("blue")
ORANGE = rgb("orange")
BLUE_TXT = rgb("blue_txt")
ORANGE_TXT = rgb("orange_txt")
TEAL_TXT = rgb("teal_txt")
GRID = rgb("grid")
LIGHT = rgb("light")


def _number(value):
    return float(value.strip(" $*").replace("−", "-").replace(",", ""))


def _summary(scores, estimate, interval):
    """Use the reported endpoints, which precede rounding of the seed values."""
    values = [_number(v) for v in scores]
    avg = _number(estimate)
    ci = [_number(v) for v in interval.strip("[]").split(",")]
    if len(values) != 5 or len(ci) != 2:
        raise ValueError("Expected five seed differences and two interval limits")
    # Rounding tolerance for the consistency check, in percentage points.
    half_width = 2.7764451052 * stdev(values) / sqrt(5)
    if not abs(mean(values) - avg) < 0.0011 or not all(
        abs(mean(values) + s * half_width - x) < 0.0018 for s, x in zip([-1, 1], ci)
    ):
        raise ValueError("Seed differences and paired interval disagree")
    return {"seeds": values, "mean": avg, "CI": ci}


def _independent_row(table, split):
    rows = [r for r in table[1:] if r[:2] == ["PriorBridge − LSR", split]]
    if len(rows) != 1:
        raise ValueError(f"Expected one PriorBridge − LSR row for {split}")
    return rows[0]


def extract(tables):
    """Build the four panels from the same tables used in the numeric report."""
    d = {"frozen_pp": {}, "independent_pp": {}, "scores_pct": {}, "exclusive": []}
    if tables["S2.2"][0][2:7] != [f"s{v}" for v in SEEDS]:
        raise ValueError("Unexpected independent training seed order")
    for k, split in enumerate(SPLITS):
        table = tables[("S3.3", "S3.6")[k]]
        if table[0][1 + k : 6 + k] != [str(v) for v in SEEDS]:
            raise ValueError("Unexpected intervention seed order")
        frozen = d["frozen_pp"][split] = {}
        for row in table[1:]:
            if k and row[0] != "Subset":
                continue
            row = row[k:]
            key = row[0]
            if key in CONTRASTS:
                if key in frozen:
                    raise ValueError(f"Duplicate contrast {key}")
                frozen[key] = _summary(row[1:6], row[6], row[8])
        if set(frozen) != set(CONTRASTS):
            raise ValueError("Expected five displayed intervention contrasts")
        seeds = _independent_row(tables["S2.2"], split)
        summary = _independent_row(tables["4"], split)
        d["independent_pp"][split] = _summary(seeds[2:7], summary[2], summary[4])

    for metric, key in [("F1", "S4.1"), ("AP", "S4.2")]:
        table = tables[key]
        scores = d["scores_pct"][metric] = {}
        for row in table[1:]:
            label, n = row[0].split(" (")
            scores[label] = {"n": int(n.rstrip(")"))}
            for model in MODELS:
                avg, sd = map(_number, row[table[0].index(model)].split("±"))
                if not 0 <= avg - sd <= avg + sd <= 100:
                    raise ValueError("Check per-label means and SDs")
                scores[label][model] = {"mean": avg, "SD": sd}
        if list(scores) != LABELS or [r["n"] for r in scores.values()] != [
            150,
            150,
            149,
            150,
            150,
            150,
        ]:
            raise ValueError("Unexpected test label order or support")

    table = tables["S8"]
    if table[0][4:6] != ["PriorBridge-only hits", "LSR-only hits"]:
        raise ValueError("Wrong order of exclusive hit columns")
    e = d["exclusive"]
    for row in table[1:]:
        e.append(
            {"n": int(_number(row[1])), "PriorBridge": _number(row[4]), "LSR": _number(row[5])}
        )
    if [row["n"] for row in e] != [4, 461, 167, 632]:
        raise ValueError("Unexpected test patch counts")
    for key in ["n", *MODELS]:
        if not isclose(sum(r[key] for r in e[:-1]), e[-1][key]):
            raise ValueError("Exclusive counts do not sum to the reported totals")
    if not isclose(
        (e[-1]["PriorBridge"] - e[-1]["LSR"]) * 100 / e[-1]["n"],
        d["independent_pp"]["Test"]["mean"],
        abs_tol=0.000501,
    ):
        raise ValueError("Net count differs from the test exact-set contrast")
    return d


def draw():
    from .tables import get_tables

    d = extract(get_tables())
    fig, ax = canvas(428)

    def text(x, y, s, size=8.1, c=BODY, align="left", bold=False, rot=0):
        return ax.text(
            x,
            y,
            s,
            ha=align,
            va="center",
            fontsize=size,
            color=c,
            fontweight="bold" if bold else "normal",
            zorder=8,
            rotation=rot,
        )

    def line(x, y, x2, y2, c=GRID, lw=0.48, z=1, ls="-"):
        ax.plot((x, x2), (y, y2), color=c, lw=lw, zorder=z, ls=ls)

    def rect(x, y, w, h, c, z=0):
        ax.add_patch(Rectangle((x, y), w, h, edgecolor="none", facecolor=c, zorder=z))

    def spot(x, y, c, m="o", sz=5.0, empty=False):
        ax.plot(
            x,
            y,
            marker=m,
            ms=sz,
            mfc="white" if empty else c,
            mec=c if empty else "white",
            mew=0.78 if empty else 0.55,
            linestyle="none",
            zorder=6,
        )

    def key(x, y, c, m, name, empty=False, sz=5.8):
        spot(x, y, c, m, sz, empty)
        text(x + 5.3, y, name, 8.05, BODY)

    def title(x, y, letter, s):
        text(x, y, "(" + letter + ")  " + s, 9.6, INK, bold=True)

    def change(x, digits=3):
        return f"{x:+.{digits}f}".replace("-", "−")

    def vaxis(x, x2, t, b, lo, hi, limit=None):
        def tr(v):
            return b - (v - lo) / (hi - lo) * (b - t)

        for k in range(lo, hi + 1):
            line(
                x,
                tr(k),
                limit if limit and k == hi else x2,
                tr(k),
                AXIS if k == 0 else GRID,
                0.75 if k == 0 else 0.48,
            )
            text(x - 4, tr(k), str(k).replace("-", "−"), 8, AXIS, "right")
        line(x, t, x, b, AXIS, 0.58)
        line(x, b, x2, b, AXIS, 0.58)
        text(x - 19, (b + t) / 2, "Δ exact-set accuracy (pp)", 8.45, BODY, "center", rot=90)
        return tr

    def interval(x, tr, entry, color, shape, show_seeds):
        m = entry["mean"]
        y = tr(m)
        a, b = map(tr, entry["CI"])
        line(x, a, x, b, color, 1.2, 4)
        for v in (a, b):
            line(x - 2.9, v, x + 2.9, v, color, 1, 4)
        spot(x, y, color, shape, 5.9 if shape == "s" else 5.1)
        if show_seeds:
            # Dodge tied or near-tied seeds horizontally, never vertically.
            used = []
            vals = entry["seeds"]
            for v in vals:
                yy = tr(v)
                for offset in (-5.5, 5.5, -9.1, 9.1):
                    if all((offset - u) ** 2 + (yy - z) ** 2 > 3.55**2 for u, z in used):
                        used.append((offset, yy))
                        break
                else:
                    raise ValueError("Seed markers overlap")
                spot(x + offset, yy, color, "o", 2.45, True)
        top = min(a, b, *map(tr, entry["seeds"])) if show_seeds else min(a, b)
        text(
            x,
            top - (6.9 if show_seeds else 6.3),
            f"{m:.3f}" if show_seeds else change(m),
            7.9,
            TEAL_TXT if color == TEST else AXIS,
            "center",
            True,
        )

    def frozen(d):
        title(1, 7.5, "a", "Frozen PriorBridge")
        key(120, 7.5, VAL, "s", "Validation")
        key(180, 7.5, TEST, "D", "Test")
        key(222, 7.5, AXIS, "o", "Seed", True, 3.6)
        x0, x1 = 26, 252
        top, bot = 31, 141
        n = len(CONTRASTS)
        w = (x1 - x0) / n
        for i in (1, 3):
            rect(x0 + i * w, top, w, bot - top, LIGHT)
        tr = vaxis(x0, x1, top, bot, -1, 7)

        for xp, k, v in zip(
            (1, 45, 134, 192), "ABCD", ("Matched", "Leave-one-out mean", "Mismatched", "Zero")
        ):
            text(xp, 18.5, k, 8.1, INK, bold=True)
            text(xp + 8, 18.5, v, 8.1, AXIS)
        ci = rgb("ci_legend")
        vertices = [
            (224.5, 21.5),
            (224.5, 14),
            (222.3, 21.5),
            (226.7, 21.5),
            (222.3, 14),
            (226.7, 14),
        ]
        symbol = Path(vertices, [Path.MOVETO, Path.LINETO] * 3)
        ax.add_patch(PathPatch(symbol, fill=False, edgecolor=ci, linewidth=1, capstyle="butt"))
        text(229.2, 18.5, "95% CI", 8.1, ci)
        for i, keyname in enumerate(CONTRASTS):
            x = x0 + (i + 0.5) * w
            text(x, 149, keyname, 8.55, INK, "center", True)
            for j, (sp, c, m) in enumerate(zip(SPLITS, (VAL, TEST), ("s", "D"))):
                entry = d["frozen_pp"][sp][keyname]
                interval(x + (2 * j - 1) * 11.2, tr, entry, c, m, True)

    def independent(d):
        title(267, 7.5, "b", "Independent training")
        text(267, 18.5, "PriorBridge − LSR by training seed and mean (95% CI)", 8.1, AXIS)
        key(392, 7.5, VAL, "s", "Validation")
        key(443, 7.5, TEST, "D", "Test")
        x0, x1 = 292, W - 2
        top, bot = 31, 141
        border = x1 - 50
        rect(border, top, x1 - border, bot - top, rgb("mean_fill"))
        tr = vaxis(x0, x1, top + 4, bot, -3, 3, border)
        for i, seed in enumerate(SEEDS):
            x = x0 + (i + 0.5) * (border - x0) / 5
            text(x, 149, str(seed), 8.5, INK, "center")
            for j, (sp, c, m) in enumerate(zip(SPLITS, (VAL, TEST), ("s", "D"))):
                v = d["independent_pp"][sp]["seeds"][i]
                xp = x + (2 * j - 1) * 4.2
                line(xp, tr(0), xp, tr(v), c, 1, 3)
                spot(xp, tr(v), c, m, 5.6)
        x = (x1 + border) / 2
        text(x, 149, "Mean", 8.55, INK, "center", True)
        for j, (sp, c, m) in enumerate(zip(SPLITS, (VAL, TEST), ("s", "D"))):
            interval(x + (2 * j - 1) * 11.2, tr, d["independent_pp"][sp], c, m, False)

    def scores(d):
        title(1, 168, "c", "Test performance by label")
        key(201, 168, BLUE, "s", "LSR")
        key(245, 168, ORANGE, "o", "PriorBridge")
        text(W - 2, 168, "Five-seed mean ± 1 SD", 8.1, AXIS, "right")
        text(1, 182, "Label", 8.1, AXIS, bold=True)
        text(75, 182, "n", 8.1, AXIS, "right", True)
        y0, y1 = 189, 298
        dy = (y1 - y0) / 6
        for j, lbl in enumerate(LABELS):
            yc = y0 + dy * (j + 0.5)
            text(1, yc, lbl, 8.25)
            text(75, yc, str(d["scores_pct"]["F1"][lbl]["n"]), 8.05, AXIS, "right")
            if j % 2 == 1:
                rect(0, y0 + dy * j, W, dy, LIGHT)
        for metric, x0, x1, lo, hi, xtitle in [
            ("F1", 88, 235, 70, 95, "F1 (%)"),
            ("AP", 283, 430, 75, 100, "Average precision (%)"),
        ]:
            text((x0 + x1) / 2, 182, xtitle, 8.6, INK, "center", True)
            text(x1 + 33, 182, "Mean", 8, AXIS, "right", True)

            def cv(v):
                return x0 + (v - lo) / (hi - lo) * (x1 - x0)

            for t in range(lo, hi + 1, 5):
                xx = cv(t)
                text(xx, y1 + 7, str(t), 8.0, AXIS, "center")
                line(xx, y0, xx, y1)
            line(x0, y1, x1, y1, AXIS, 0.56)
            for j, lbl in enumerate(LABELS):
                yc = y0 + dy * (j + 0.5)
                for k, (model, c, txt, m) in enumerate(
                    zip(MODELS, (BLUE, ORANGE), (BLUE_TXT, ORANGE_TXT), ("s", "o"))
                ):
                    v = d["scores_pct"][metric][lbl][model]
                    y = yc + (2 * k - 1) * 4.1
                    a = v["mean"]
                    sd = v["SD"]
                    if not lo < a - sd <= a + sd < hi:
                        raise ValueError("Label summary outside the fixed plot range")
                    xL, xR = cv(a - sd), cv(a + sd)
                    line(xL, y, xR, y, c, 1.15, 3)
                    for xp in [xL, xR]:
                        line(xp, y - 1.85, xp, y + 1.85, c, 0.87, 4)
                    spot(cv(a), y, c, m, 5.65)
                    text(x1 + 33, y, f"{a:.2f}", 7.7, txt, "right", True)
        line(0, y0, W, y0, GRID, 0.6)

    def exclusive(d):
        title(1, 324, "d", "Test patches correct under only one model")
        text(W - 2, 324, "Mean counts across five seeds", 8.1, AXIS, "right")
        text(1, 339, "True labels", 8.15, AXIS, bold=True)
        text(75, 339, "n", 8.15, AXIS, "right", True)
        cx = 250
        scale = 2.79
        text(cx - 77, 339, "LSR only", 8.55, BLUE_TXT, "center", True)
        text(cx + 77, 339, "PriorBridge only", 8.55, ORANGE_TXT, "center", True)
        text(W - 4, 339, "Net change", 8.15, AXIS, "right", True)
        y0, y1 = 346, 415
        for v in [-50, -40, -30, -20, -10, 0, 10, 20, 30, 40, 50]:
            xx = cx + v * scale
            line(xx, y0, xx, y1, AXIS if v == 0 else GRID, 0.72 if v == 0 else 0.48, 2)
            text(xx, y1 + 7, str(abs(v)), 8, AXIS, "center")
        line(0, y0, W, y0, GRID, 0.6)
        line(0, 395, W, 395, rgb("total_rule"), 0.68)
        for j, (entry, label, y) in enumerate(
            zip(d["exclusive"], ("0", "1", "≥2", "All"), (354, 370, 386, 405))
        ):
            bold = j == 3
            text(1, y, label, 8.5, INK, "left", bold)
            text(75, y, str(entry["n"]), 8.15, INK if bold else AXIS, "right", bold)
            for k, (model, color) in enumerate(zip(MODELS, (BLUE, ORANGE))):
                value = entry[model]
                shift = 2 * k - 1
                xend = cx + shift * value * scale
                rect(min(cx, xend), y - 4.85, abs(xend - cx), 9.7, color, 3)
                text(
                    xend + shift * 3.2,
                    y,
                    f"{value:.1f}",
                    8.25,
                    INK,
                    "left" if k else "right",
                    bold,
                )
            net = entry["PriorBridge"] - entry["LSR"]
            text(W - 4, y, change(net, 1), 8.5, INK, "right", bold)
        line(cx, 346, cx, 415, AXIS, 0.45, 5)

    frozen(d)
    independent(d)
    scores(d)
    exclusive(d)
    return fig


def main(argv=None):
    export(arguments(__doc__, argv), 4, "Frozen interventions versus independent training", draw)


if __name__ == "__main__":
    main()

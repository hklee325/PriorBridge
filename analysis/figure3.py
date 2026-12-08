"""Render the manuscript layout for Figure 3 from aggregate statistics."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

from .figure_style import figure_args, palette, register_fonts, RESULTS

LABELS_RAW = ["Crack", "Spallation", "Efflorescence", "ExposedBars", "Corrosion", "Background"]
LABELS_SHORT = ["Crack", "Spall.", "Efflor.", "Exp. Bars", "Corros.", "Backgr."]

# Pure achromatic neutrals only
C_WHITE = palette()["figure_neutrals"]["fig3_white"]
C_GRID = palette()["figure_neutrals"]["fig3_grid"]
C_BORDER_SOFT = palette()["figure_neutrals"]["fig3_border_soft"]
C_GRAY_MID = palette()["figure_neutrals"]["fig3_gray_mid"]
C_MUTED = palette()["figure_neutrals"]["fig3_muted"]
C_DARK = palette()["figure_neutrals"]["fig3_dark"]


def hex_to_rgb01(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def make_p3_seq_colormap(pal: dict):
    """Continuous [0, 1] ramp using strictly locked P3 stops (no synthetic darkening)."""
    stops = [
        (0.00, hex_to_rgb01(C_WHITE)),
        (0.16, hex_to_rgb01(pal["P3"])),      # Ice Tint
        (0.38, hex_to_rgb01(pal["P2"][3])),   # Sky
        (0.68, hex_to_rgb01(pal["P1"])),      # Slate Blue
        (1.00, hex_to_rgb01(pal["P2"][2])),   # Indigo
    ]

    def cmap(val: float) -> tuple[float, float, float]:
        v = max(0.0, min(1.0, float(val)))
        for i in range(len(stops) - 1):
            t0, col0 = stops[i]
            t1, col1 = stops[i + 1]
            if v <= t1 or i == len(stops) - 2:
                w = (v - t0) / max(t1 - t0, 1e-9)
                return tuple(col0[k] + w * (col1[k] - col0[k]) for k in range(3))
        return stops[-1][1]

    return cmap


def load_matrix_csv(path: Path) -> np.ndarray:
    mat = np.zeros((6, 6), dtype=np.float64)
    with path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for i, r in enumerate(rows):
        for j, cname in enumerate(LABELS_RAW):
            mat[i, j] = float(r[cname])
    return mat


def load_edge_summary() -> tuple[np.ndarray, list[dict[str, str]]]:
    mat_A = np.zeros((6, 6), dtype=np.float64)
    idx = {name: i for i, name in enumerate(LABELS_RAW)}
    with (RESULTS / "phase2a_all_edges_5seed_summary.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        mat_A[idx[r["row_i_target_node"]], idx[r["col_j_source_node"]]] = float(r["A_mean_5seed"])
    return mat_A, rows


def load_gates() -> list[tuple[int, float]]:
    out = []
    with (RESULTS / "task_b_gate_summary.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.append((int(r["seed"]), float(r["best_alpha_tanh"])))
    return out


def draw_heatmap(
    c: canvas.Canvas,
    x0: float,
    y0: float,
    size: float,
    mat: np.ndarray,
    title: str,
    subtitle: str,
    row_axis_label: str,
    col_axis_label: str,
    cmap,
    fonts: tuple[str, str, str],
    mask_diagonal: bool = False,
) -> None:
    f_reg, f_bold, f_ital = fonts
    cell = size / 6.0

    c.setFillColor(colors.HexColor(C_DARK))
    c.setFont(f_bold, 8.8)
    c.drawString(x0 - 11.0 * mm, y0 + size + 6.4 * mm, title)
    c.setFillColor(colors.HexColor(C_MUTED))
    c.setFont(f_reg, 7.1)
    c.drawString(x0 - 11.0 * mm, y0 + size + 2.6 * mm, subtitle)

    for i in range(6):
        for j in range(6):
            cx = x0 + j * cell
            cy = y0 + (5 - i) * cell
            if mask_diagonal and i == j:
                c.setFillColor(colors.HexColor(C_GRID))
                c.setStrokeColor(colors.HexColor(C_WHITE))
                c.setLineWidth(0.6)
                c.rect(cx, cy, cell, cell, fill=1, stroke=1)
                c.setStrokeColor(colors.HexColor(C_BORDER_SOFT))
                c.setLineWidth(0.45)
                c.line(cx + 1.4, cy + 1.4, cx + cell - 1.4, cy + cell - 1.4)
                c.setFillColor(colors.HexColor(C_MUTED))
                c.setFont(f_reg, 7.0)
                c.drawCentredString(cx + cell / 2.0, cy + cell / 2.0 - 2.3, "0*")
            else:
                val = mat[i, j]
                r, g, b = cmap(val)
                c.setFillColorRGB(r, g, b)
                c.setStrokeColor(colors.HexColor(C_WHITE))
                c.setLineWidth(0.6)
                c.rect(cx, cy, cell, cell, fill=1, stroke=1)
                lum = 0.299 * r + 0.587 * g + 0.114 * b
                txt_col = colors.HexColor(C_WHITE if lum < 0.55 else C_DARK)
                c.setFillColor(txt_col)
                c.setFont(f_bold if (i == j or val >= 0.14) else f_reg, 7.0)
                s = "<.01" if (0 < val < 0.005) else f"{val:.2f}"
                c.drawCentredString(cx + cell / 2.0, cy + cell / 2.0 - 2.3, s)

    c.setStrokeColor(colors.HexColor(C_MUTED))
    c.setLineWidth(0.75)
    c.rect(x0, y0, size, size, fill=0, stroke=1)

    c.setFillColor(colors.HexColor(C_DARK))
    c.setFont(f_reg, 7.1)
    for i, lab in enumerate(LABELS_SHORT):
        cy = y0 + (5 - i) * cell + cell / 2.0 - 2.3
        c.drawRightString(x0 - 1.6 * mm, cy, lab)

    for j, lab in enumerate(LABELS_SHORT):
        cx = x0 + j * cell + cell / 2.0
        c.saveState()
        c.translate(cx + 0.8 * mm, y0 - 2.0 * mm)
        c.rotate(35)
        c.setFont(f_reg, 7.1)
        c.setFillColor(colors.HexColor(C_DARK))
        c.drawRightString(0, 0, lab)
        c.restoreState()

    c.setFillColor(colors.HexColor(C_MUTED))
    c.setFont(f_ital, 7.2)
    c.drawCentredString(x0 + size / 2.0, y0 - 12.8 * mm, col_axis_label)
    c.saveState()
    c.translate(x0 - 15.8 * mm, y0 + size / 2.0)
    c.rotate(90)
    c.drawCentredString(0, 0, row_axis_label)
    c.restoreState()


def draw_colorbar(c: canvas.Canvas, x: float, y: float, w: float, h: float, cmap, fonts: tuple[str, str, str]) -> None:
    f_reg, _, _ = fonts
    n_steps = 120
    dh = h / n_steps
    for s in range(n_steps):
        v = s / float(n_steps - 1)
        r, g, b = cmap(v)
        c.setFillColorRGB(r, g, b)
        c.setStrokeColorRGB(r, g, b)
        c.rect(x, y + s * dh, w, dh + 0.3, fill=1, stroke=1)
    c.setStrokeColor(colors.HexColor(C_MUTED))
    c.setLineWidth(0.6)
    c.rect(x, y, w, h, fill=0, stroke=1)

    c.setFillColor(colors.HexColor(C_DARK))
    c.setFont(f_reg, 7.0)
    for tick in [0.0, 0.25, 0.50, 0.75, 1.00]:
        ty = y + tick * h
        c.line(x + w, ty, x + w + 1.1 * mm, ty)
        c.drawString(x + w + 1.8 * mm, ty - 2.3, f"{tick:.2f}")
    c.saveState()
    c.translate(x + w + 11.4 * mm, y + h / 2.0)
    c.rotate(90)
    c.setFont(f_reg, 7.2)
    c.setFillColor(colors.HexColor(C_MUTED))
    c.drawCentredString(0, 0, "Shared Scale [0, 1]")
    c.restoreState()


def draw_panel_d(
    c: canvas.Canvas,
    x0: float,
    y0: float,
    w: float,
    h: float,
    edge_rows: list[dict[str, str]],
    gates: list[tuple[int, float]],
    pal: dict,
    fonts: tuple[str, str, str],
) -> None:
    """Panel (d): External dark right-aligned percentage labels (zero overflow over bars!)."""
    f_reg, f_bold, f_ital = fonts
    c.setFillColor(colors.HexColor(C_DARK))
    c.setFont(f_bold, 8.8)
    c.drawString(x0, y0 + h + 6.4 * mm, "(d) Edge Retention, Variability, and Gate")
    c.setFillColor(colors.HexColor(C_MUTED))
    c.setFont(f_reg, 7.1)
    c.drawString(x0, y0 + h + 2.6 * mm, "Val. 5-seed mean (N = 616); ReLU tol = 1e-12")

    triad_pairs = [
        ("ExposedBars", "Spallation", "Exp. \u2190 Spall."),
        ("Spallation", "ExposedBars", "Spall. \u2190 Exp."),
        ("ExposedBars", "Corrosion", "Exp. \u2190 Corr."),
        ("Corrosion", "Spallation", "Corr. \u2190 Spall."),
        ("Corrosion", "ExposedBars", "Corr. \u2190 Exp."),
        ("Spallation", "Corrosion", "Spall. \u2190 Corr."),
    ]
    edge_map = {(r["row_i_target_node"], r["col_j_source_node"]): r for r in edge_rows}
    triad_set = {(a, b) for a, b, _ in triad_pairs}
    non_triad_pos = [
        r for r in edge_rows
        if r["is_diagonal"] == "0" and float(r["P_off"]) > 0.0 and (r["row_i_target_node"], r["col_j_source_node"]) not in triad_set
    ]
    zero_prior_bg = [
        r for r in edge_rows
        if r["is_diagonal"] == "0" and float(r["P_off"]) == 0.0
    ]

    bar_items = []
    for ti, sj, label in triad_pairs:
        r = edge_map[(ti, sj)]
        bar_items.append((
            label,
            float(r["U_pos_frac_5seed"]) * 100.0,
            float(r["R_mean_5seed"]),
            float(r["A_std_within_seed_mean"]),
            True,
        ))
    bar_items.append((
        "Other 14 pos.",
        float(np.mean([float(r["U_pos_frac_5seed"]) for r in non_triad_pos])) * 100.0,
        float(np.mean([float(r["R_mean_5seed"]) for r in non_triad_pos])),
        float(np.mean([float(r["A_std_within_seed_mean"]) for r in non_triad_pos])),
        False,
    ))
    bar_items.append((
        "10 BG edges",
        float(np.mean([float(r["U_pos_frac_5seed"]) for r in zero_prior_bg])) * 100.0,
        float(np.mean([float(r["R_mean_5seed"]) for r in zero_prior_bg])),
        float(np.mean([float(r["A_std_within_seed_mean"]) for r in zero_prior_bg])),
        False,
    ))

    gate_h = 14.5 * mm
    chart_y0 = y0 + gate_h + 6.4 * mm
    chart_h = h - gate_h - 10.0 * mm

    # Clean dedicated columns: [label 21.5mm] [bar 27.0mm] [Active% right-aligned 12.2mm] [R/SD(A) 20.5mm]
    lab_w = 21.5 * mm
    bar_w = 27.0 * mm
    pct_col_w = 12.2 * mm
    bar_x0 = x0 + lab_w
    pct_right_x = bar_x0 + bar_w + pct_col_w
    annot_x = pct_right_x + 2.6 * mm

    leg_y = chart_y0 + chart_h + 1.1 * mm
    c.setFillColor(colors.HexColor(pal["P1"]))
    c.rect(x0, leg_y, 2.6 * mm, 2.3 * mm, fill=1, stroke=0)
    c.setFillColor(colors.HexColor(C_DARK))
    c.setFont(f_reg, 7.0)
    c.drawString(x0 + 3.3 * mm, leg_y + 0.1 * mm, "Active")

    c.setFillColor(colors.HexColor(pal["P4"]))
    c.setStrokeColor(colors.HexColor(pal["P0"]))
    c.setLineWidth(0.5)
    c.rect(x0 + 15.0 * mm, leg_y, 2.6 * mm, 2.3 * mm, fill=1, stroke=1)
    c.setFillColor(colors.HexColor(C_DARK))
    c.drawString(x0 + 18.3 * mm, leg_y + 0.1 * mm, "Clipped")

    c.setFillColor(colors.HexColor(C_MUTED))
    c.setFont(f_bold, 7.0)
    c.drawRightString(pct_right_x, leg_y + 0.1 * mm, "Act.%")
    c.drawString(annot_x, leg_y + 0.1 * mm, "R / SD(A)")

    c.setStrokeColor(colors.HexColor(C_GRID))
    c.setLineWidth(0.5)
    for pct in [0, 50, 100]:
        gx = bar_x0 + (pct / 100.0) * bar_w
        c.line(gx, chart_y0, gx, chart_y0 + chart_h)
        c.setFillColor(colors.HexColor(C_MUTED))
        c.setFont(f_reg, 7.0)
        c.drawCentredString(gx, chart_y0 - 3.3 * mm, f"{pct}%")

    n_rows = len(bar_items)
    sep_gap = 2.4 * mm  # Clean breathing room around dashed separator between triad and summary rows
    row_step = (chart_h - sep_gap) / n_rows
    bh = row_step * 0.62

    for idx_r, (lab, act_pct, r_mean, a_sd, is_triad) in enumerate(bar_items):
        extra_shift = sep_gap if idx_r >= 6 else 0.0
        ry = chart_y0 + chart_h - (idx_r + 1) * row_step - extra_shift + (row_step - bh) / 2.0
        if idx_r == 6:
            sep_y = chart_y0 + chart_h - 6 * row_step - sep_gap / 2.0
            c.setStrokeColor(colors.HexColor(C_GRAY_MID))
            c.setDash(2, 2)
            c.setLineWidth(0.5)
            c.line(x0, sep_y, x0 + w, sep_y)
            c.setDash()

        c.setFillColor(colors.HexColor(C_DARK if is_triad else C_MUTED))
        c.setFont(f_reg if is_triad else f_ital, 7.0)
        c.drawRightString(bar_x0 - 1.5 * mm, ry + bh / 2.0 - 2.3, lab)

        # Clipped background bar
        c.setFillColor(colors.HexColor(pal["P4"]))
        c.setStrokeColor(colors.HexColor(pal["P0"]))
        c.setLineWidth(0.4)
        c.rect(bar_x0, ry, bar_w, bh, fill=1, stroke=1)

        # Active foreground bar
        aw = (act_pct / 100.0) * bar_w
        if aw > 0.3:
            c.setFillColor(colors.HexColor(pal["P1"] if is_triad else pal["P2"][2]))
            c.rect(bar_x0, ry, aw, bh, fill=1, stroke=0)

        # Crisp dark text OUTSIDE the bar, right-aligned in dedicated column!
        c.setFillColor(colors.HexColor(C_DARK))
        c.setFont(f_bold if is_triad else f_reg, 7.0)
        c.drawRightString(pct_right_x, ry + bh / 2.0 - 2.3, f"{act_pct:.1f}%")

        # R_mean / SD(A) column
        c.setFillColor(colors.HexColor(C_MUTED if not is_triad else C_DARK))
        c.setFont(f_reg, 7.0)
        r_str = f"{r_mean:+.2f}".replace("-", "\u2212")
        c.drawString(annot_x, ry + bh / 2.0 - 2.3, f"{r_str}/{a_sd:.2f}")

    c.setFillColor(colors.HexColor(C_MUTED))
    c.setFont(f_ital, 7.0)
    c.drawCentredString(bar_x0 + bar_w / 2.0, chart_y0 - 6.8 * mm, "Active share (%)")

    # Compact gate summary box at bottom
    box_y = y0 - 2.5 * mm
    box_h = gate_h + 1.0 * mm
    c.setFillColor(colors.HexColor(pal["P3"]))
    c.setStrokeColor(colors.HexColor(C_BORDER_SOFT))
    c.setLineWidth(0.6)
    c.roundRect(x0, box_y, w, box_h, 2.0, fill=1, stroke=1)

    abs_vals = [abs(v) for _, v in gates]
    c.setFillColor(colors.HexColor(C_DARK))
    c.setFont(f_bold, 7.0)
    c.drawString(
        x0 + 1.8 * mm,
        box_y + box_h - 4.4 * mm,
        f"Best-val gate \u03b1 = tanh(a) (mean |\u03b1| = {np.mean(abs_vals):.3f} \u00b1 {np.std(abs_vals, ddof=1):.3f}):",
    )

    strip_x0 = x0 + 1.5 * mm
    strip_w = w - 3.0 * mm
    col_w = strip_w / 5.0
    for idx_g, (sd, aval) in enumerate(gates):
        gx = strip_x0 + idx_g * col_w
        pill_col = pal["P0"] if aval > 0 else pal["P1"]
        c.setFillColor(colors.HexColor(pill_col))
        c.roundRect(gx + 0.5 * mm, box_y + 1.8 * mm, col_w - 1.0 * mm, 6.8 * mm, 1.4, fill=1, stroke=0)
        c.setFillColor(colors.HexColor(C_WHITE))
        c.setFont(f_bold, 7.0)
        av_s = f"{aval:+.2f}".replace("-", "\u2212")
        c.drawCentredString(gx + col_w / 2.0, box_y + 4.0 * mm, f"{sd}:{av_s}")


def main() -> None:
    args = figure_args(__doc__)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    pal = palette()
    cmap = make_p3_seq_colormap(pal)
    fonts = register_fonts(args.font_dir)

    P_off = load_matrix_csv(RESULTS / "task_a_prior_P_off.csv")
    A_static = load_matrix_csv(RESULTS / "task_a_static_adjacency.csv")
    A_mean, edge_rows = load_edge_summary()
    gates = load_gates()

    W_MM, H_MM = 159.5, 152.0
    W, H = W_MM * mm, H_MM * mm
    pdf_path = out / "Figure3.pdf"
    png_path = out / "Figure3_preview.png"

    c = canvas.Canvas(str(pdf_path), pagesize=(W, H))
    c.setTitle("Figure 3 (P3 Palette) - Empirical relations and learned residual behavior")
    c.setFillColor(colors.HexColor(C_WHITE))
    c.rect(0, 0, W, H, fill=1, stroke=0)

    hm_size = 44.0 * mm
    top_y = H - 55.0 * mm
    bot_y = 17.5 * mm
    left_x = 19.5 * mm
    mid_x = 84.5 * mm

    draw_heatmap(
        c, left_x, top_y, hm_size, P_off,
        title="(a) Empirical Prior P_off",
        subtitle="Pre-norm Pr(y_j=1 | y_i=1), N_tr=6,481",
        row_axis_label="Condition label i",
        col_axis_label="Target label j",
        cmap=cmap,
        fonts=fonts,
        mask_diagonal=True,
    )

    draw_heatmap(
        c, mid_x, top_y, hm_size, A_static,
        title="(b) Static-Only A_static",
        subtitle="Row-normalized I + P_off (fixed)",
        row_axis_label="Target node i",
        col_axis_label="Source node j",
        cmap=cmap,
        fonts=fonts,
        mask_diagonal=False,
    )

    draw_colorbar(c, mid_x + hm_size + 3.5 * mm, top_y, 3.6 * mm, hm_size, cmap, fonts)

    draw_heatmap(
        c, left_x, bot_y, hm_size, A_mean,
        title="(c) PriorBridge Mean A(x)",
        subtitle="Val. mean (5 seeds \u00d7 616, row-norm)",
        row_axis_label="Target node i",
        col_axis_label="Source node j",
        cmap=cmap,
        fonts=fonts,
        mask_diagonal=False,
    )

    draw_panel_d(c, mid_x - 10.0 * mm, bot_y - 1.5 * mm, 82.0 * mm, hm_size + 1.5 * mm, edge_rows, gates, pal, fonts)

    c.showPage()
    c.save()

    doc = pdfium.PdfDocument(str(pdf_path))
    page = doc[0]
    bitmap = page.render(scale=600.0 / 72.0)
    pil_img = bitmap.to_pil()
    pil_img.save(png_path, dpi=(600, 600))
    print(f"Saved {pdf_path} and {png_path} ({pil_img.size[0]}x{pil_img.size[1]} px @ 600 DPI)")


if __name__ == "__main__":
    main()

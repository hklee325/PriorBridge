"""Render the manuscript layout for Figure 4 from aggregate statistics."""

from __future__ import annotations

import csv
from pathlib import Path

import pypdfium2 as pdfium
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

from .figure_style import figure_args, palette, register_fonts, RESULTS

LABELS_RAW = ["Crack", "Spallation", "Efflorescence", "ExposedBars", "Corrosion", "Background"]
LABELS_DISP = ["Crack", "Spallation", "Efflor.", "Exp. Bars", "Corrosion", "Backgr."]

C_WHITE = palette()["figure_neutrals"]["fig4_white"]
C_BAND = palette()["figure_neutrals"]["fig4_band"]
C_GRID = palette()["figure_neutrals"]["fig4_grid"]
C_GRAY_LIGHT = palette()["figure_neutrals"]["fig4_gray_light"]
C_GRAY_MID = palette()["figure_neutrals"]["fig4_gray_mid"]
C_MUTED = palette()["figure_neutrals"]["fig4_muted"]
C_DARK = palette()["figure_neutrals"]["fig4_dark"]


def fmt_signed(v: float, decimals: int = 2) -> str:
    return f"{v:+.{decimals}f}".replace("-", "\u2212")


def load_per_class() -> dict[tuple[str, str], dict[str, float]]:
    out = {}
    with (RESULTS / "task_c_per_class_summary.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[(r["model"], r["class"])] = {
                "support": int(r["support_pos"]),
                "f1_mean": float(r["f1_mean"]),
                "f1_sd": float(r["f1_sd"]),
            }
    return out


def load_closure() -> list[dict[str, str]]:
    with (RESULTS / "task0_closure_total_cardinality.csv").open("r", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["partition"] == "total_cardinality_fine"]


def load_transitions() -> dict[str, float]:
    with (RESULTS / "task_d_static_vs_pb_transitions.csv").open("r", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["seed"].isdigit()]
    n = float(len(rows))
    return {
        "both_correct": sum(float(r["both_correct"]) for r in rows) / n,
        "only_pb": sum(float(r["only_priorbridge_correct"]) for r in rows) / n,
        "only_static": sum(float(r["only_static_correct"]) for r in rows) / n,
        "both_wrong": sum(float(r["both_wrong"]) for r in rows) / n,
        "net_samples": sum(float(r["net_pb_minus_static_samples"]) for r in rows) / n,
    }


def load_flips() -> list[dict[str, str]]:
    with (RESULTS / "task_d_per_label_flips.csv").open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def draw_marker(c: canvas.Canvas, x: float, y: float, shape: str, r: float, fill_hex: str) -> None:
    c.setFillColor(colors.HexColor(fill_hex))
    c.setStrokeColor(colors.HexColor(C_WHITE))
    c.setLineWidth(0.55)
    if shape == "circle":
        c.circle(x, y, r, fill=1, stroke=1)
    elif shape == "square":
        c.rect(x - r * 0.9, y - r * 0.9, r * 1.8, r * 1.8, fill=1, stroke=1)
    elif shape == "diamond":
        p = c.beginPath()
        p.moveTo(x, y + r * 1.15)
        p.lineTo(x + r * 1.15, y)
        p.lineTo(x, y - r * 1.15)
        p.lineTo(x - r * 1.15, y)
        p.close()
        c.drawPath(p, fill=1, stroke=1)
    elif shape == "triangle":
        p = c.beginPath()
        p.moveTo(x, y + r * 1.15)
        p.lineTo(x + r * 1.1, y - r * 0.85)
        p.lineTo(x - r * 1.1, y - r * 0.85)
        p.close()
        c.drawPath(p, fill=1, stroke=1)


def draw_panel_a(
    c: canvas.Canvas,
    x0: float,
    y0: float,
    w: float,
    h: float,
    pc: dict,
    pal: dict,
    fonts: tuple[str, str, str],
) -> None:
    f_reg, f_bold, _ = fonts
    c.setFillColor(colors.HexColor(C_DARK))
    c.setFont(f_bold, 8.8)
    c.drawString(x0 - 8.0 * mm, y0 + h + 10.6 * mm, "(a) Label-Wise Test F1 Score Across Compared Models (Threshold = 0.5, Seeds 43\u201347)")
    c.setFillColor(colors.HexColor(C_MUTED))
    c.setFont(f_reg, 7.1)
    c.drawString(x0 - 8.0 * mm, y0 + h + 6.8 * mm, "Points: 5-seed mean F1 (%); whiskers: \u00b11 sample SD; numeric labels show Static-only and PriorBridge")

    models = [
        ("ResNet50+BCE", C_GRAY_MID, "triangle"),
        ("Identity", pal["P2"][0], "diamond"),
        ("Static-only", pal["P1"], "square"),
        ("PriorBridge", pal["P0"], "circle"),
    ]

    leg_y = y0 + h + 2.2 * mm
    leg_x = x0 + (w - 104.0 * mm) / 2.0
    for idx_m, (mname, mcol, mshape) in enumerate(models):
        lx = leg_x + idx_m * 26.8 * mm
        draw_marker(c, lx + 1.5 * mm, leg_y + 1.2 * mm, mshape, 1.55 * mm, mcol)
        c.setFillColor(colors.HexColor(C_DARK))
        c.setFont(f_reg, 7.1)
        c.drawString(lx + 4.0 * mm, leg_y + 0.2 * mm, mname)

    y_min, y_max = 70.0, 95.0
    def y_map(v: float) -> float:
        return y0 + (v - y_min) / (y_max - y_min) * h

    grp_w = w / 6.0
    for ci in range(6):
        if ci % 2 == 1:
            c.setFillColor(colors.HexColor(C_BAND))
            c.rect(x0 + ci * grp_w, y0, grp_w, h, fill=1, stroke=0)

    for tick in [70, 75, 80, 85, 90, 95]:
        ty = y_map(tick)
        c.setStrokeColor(colors.HexColor(C_GRID) if tick > 70 else colors.HexColor(C_MUTED))
        c.setLineWidth(0.5 if tick > 70 else 0.75)
        c.line(x0, ty, x0 + w, ty)
        c.setFillColor(colors.HexColor(C_DARK))
        c.setFont(f_reg, 7.1)
        c.drawRightString(x0 - 1.6 * mm, ty - 2.3, f"{tick}")

    c.setStrokeColor(colors.HexColor(C_MUTED))
    c.setLineWidth(0.75)
    c.line(x0, y0, x0, y0 + h)
    c.saveState()
    c.translate(x0 - 9.2 * mm, y0 + h / 2.0)
    c.rotate(90)
    c.setFont(f_reg, 7.5)
    c.setFillColor(colors.HexColor(C_DARK))
    c.drawCentredString(0, 0, "Test F1 (%)")
    c.restoreState()

    offsets = [-0.27, -0.09, 0.09, 0.27]
    for ci, (cname, cdisp) in enumerate(zip(LABELS_RAW, LABELS_DISP)):
        gx_center = x0 + (ci + 0.5) * grp_w
        sup = pc[("PriorBridge", cname)]["support"]

        for mi, (mname, mcol, mshape) in enumerate(models):
            d = pc[(mname, cname)]
            mu, sd = d["f1_mean"], d["f1_sd"]
            px = gx_center + offsets[mi] * grp_w
            py = y_map(mu)
            ylo = y_map(max(y_min, mu - sd))
            yhi = y_map(min(y_max, mu + sd))

            c.setStrokeColor(colors.HexColor(mcol))
            c.setLineWidth(1.0)
            c.line(px, ylo, px, yhi)
            c.line(px - 1.0 * mm, ylo, px + 1.0 * mm, ylo)
            c.line(px - 1.0 * mm, yhi, px + 1.0 * mm, yhi)
            draw_marker(c, px, py, mshape, 1.55 * mm if mname == "PriorBridge" else 1.40 * mm, mcol)

            if mname == "Static-only":
                c.setFillColor(colors.HexColor(pal["P1"]))
                c.setFont(f_bold, 7.0)
                c.drawCentredString(px - 0.6 * mm, yhi + 1.4 * mm, f"{mu:.1f}")
            elif mname == "PriorBridge":
                c.setFillColor(colors.HexColor(pal["P0"]))
                c.setFont(f_bold, 7.0)
                c.drawCentredString(px + 1.1 * mm, yhi + 1.4 * mm, f"{mu:.1f}")

        c.setFillColor(colors.HexColor(C_DARK))
        c.setFont(f_bold, 7.3)
        c.drawCentredString(gx_center, y0 - 4.0 * mm, cdisp)
        c.setFillColor(colors.HexColor(C_MUTED))
        c.setFont(f_reg, 7.0)
        c.drawCentredString(gx_center, y0 - 7.4 * mm, f"(n={sup})")


def draw_panel_b(
    c: canvas.Canvas,
    x0: float,
    y0: float,
    w: float,
    h: float,
    closure_rows: list[dict[str, str]],
    pal: dict,
    fonts: tuple[str, str, str],
) -> None:
    """(b) Exact test cardinality closure: P0 favors PriorBridge, P1 favors Static-only, P2[2] Total."""
    f_reg, f_bold, f_ital = fonts
    c.setFillColor(colors.HexColor(C_DARK))
    c.setFont(f_bold, 8.6)
    c.drawString(x0 - 8.0 * mm, y0 + h + 7.2 * mm, "(b) Exact Test Cardinality Closure (N = 632)")
    c.setFillColor(colors.HexColor(C_MUTED))
    c.setFont(f_reg, 7.0)
    c.drawString(x0 - 8.0 * mm, y0 + h + 3.3 * mm, "Weighted PB \u2212 Static contribution (pp): coral=PB, blue=Static")

    display_map = [
        ("zero_label (total_card=0)", "Zero (n=4)"),
        ("single_label_background (total_card=1, BG=1)", "Single BG (150)"),
        ("single_label_defect (total_card=1, BG=0)", "Single def. (311)"),
        ("multi_label_card2 (total_card=2)", "Multi c=2 (76)"),
        ("multi_label_card3 (total_card=3)", "Multi c=3 (81)"),
        ("multi_label_card4plus (total_card>=4)", "Multi c\u22654 (10)"),
        ("TOTAL_ALL_TEST", "Total (N=632)"),
    ]
    by_s = {r["stratum"]: r for r in closure_rows}

    lab_w = 24.5 * mm
    annot_w = 27.5 * mm
    bar_x0 = x0 + lab_w
    bar_w = w - lab_w - annot_w
    v_min, v_max = -0.78, 1.18

    def x_map(v: float) -> float:
        return bar_x0 + (v - v_min) / (v_max - v_min) * bar_w

    zx = x_map(0.0)
    for tv in [-0.4, 0.0, 0.4, 0.8]:
        gx = x_map(tv)
        c.setStrokeColor(colors.HexColor(C_MUTED) if tv == 0.0 else colors.HexColor(C_GRID))
        c.setLineWidth(0.75 if tv == 0.0 else 0.45)
        c.line(gx, y0, gx, y0 + h)
        c.setFillColor(colors.HexColor(C_MUTED))
        c.setFont(f_reg, 7.0)
        lbl = fmt_signed(tv, 1) if tv != 0 else "0.0"
        c.drawCentredString(gx, y0 - 3.4 * mm, lbl)

    c.setFillColor(colors.HexColor(C_MUTED))
    c.setFont(f_bold, 7.0)
    c.drawString(bar_x0 + bar_w + 1.2 * mm, y0 + h + 0.4 * mm, "Acc% (\u0394Cnt)")

    n_rows = len(display_map)
    step = h / n_rows
    bh = step * 0.62

    for idx_r, (key, disp) in enumerate(display_map):
        r = by_s[key]
        n_samp = float(r["n_samples"])
        s_acc = float(r["static_correct_mean"]) / n_samp * 100.0
        p_acc = float(r["pb_correct_mean"]) / n_samp * 100.0
        contrib = float(r["contribution_to_overall_subset_acc_pp_mean"])
        dcnt = float(r["net_delta_count_mean"])
        is_tot = key == "TOTAL_ALL_TEST"

        ry = y0 + h - (idx_r + 1) * step + (step - bh) / 2.0
        if is_tot:
            sep_y = ry + bh + (step - bh) / 2.0 + 0.4
            c.setStrokeColor(colors.HexColor(C_MUTED))
            c.setLineWidth(0.65)
            c.line(x0 - 2.0 * mm, sep_y, x0 + w, sep_y)

        c.setFillColor(colors.HexColor(C_DARK))
        c.setFont(f_bold if is_tot else f_reg, 7.0)
        c.drawRightString(bar_x0 - 1.3 * mm, ry + bh / 2.0 - 2.3, disp)

        bx1 = min(zx, x_map(contrib))
        bw = abs(x_map(contrib) - zx)
        # Strict semantic color unity with Panel (a): P0=PriorBridge, P1=Static-only, P2[2]=Total!
        col = pal["P2"][2] if is_tot else (pal["P0"] if contrib >= 0 else pal["P1"])
        c.setFillColor(colors.HexColor(col))
        c.rect(bx1, ry, max(bw, 0.7), bh, fill=1, stroke=0)

        c.setFillColor(colors.HexColor(C_DARK))
        c.setFont(f_bold if is_tot else f_reg, 7.0)
        if contrib >= 0:
            c.drawString(x_map(contrib) + 0.9 * mm, ry + bh / 2.0 - 2.3, fmt_signed(contrib, 2))
        else:
            c.drawRightString(x_map(contrib) - 0.9 * mm, ry + bh / 2.0 - 2.3, fmt_signed(contrib, 2))

        c.setFillColor(colors.HexColor(C_DARK if is_tot else C_MUTED))
        c.setFont(f_bold if is_tot else f_reg, 7.0)
        c.drawString(
            bar_x0 + bar_w + 1.2 * mm,
            ry + bh / 2.0 - 2.3,
            f"{s_acc:.1f}\u2192{p_acc:.1f} ({fmt_signed(dcnt, 1)})",
        )

    c.setFillColor(colors.HexColor(C_MUTED))
    c.setFont(f_ital, 7.0)
    c.drawCentredString(bar_x0 + bar_w / 2.0, y0 - 7.0 * mm, "Weighted delta (pp)")


def draw_panel_c(
    c: canvas.Canvas,
    x0: float,
    y0: float,
    w: float,
    h: float,
    trans: dict[str, float],
    flips: list[dict[str, str]],
    pal: dict,
    fonts: tuple[str, str, str],
) -> None:
    """(c) Transitions & label flips with strict color unity: P0=PB, P1=Static, P2[1]=Both OK."""
    f_reg, f_bold, f_ital = fonts
    c.setFillColor(colors.HexColor(C_DARK))
    c.setFont(f_bold, 8.6)
    c.drawString(x0, y0 + h + 7.2 * mm, "(c) Transitions & Label Flips")
    c.setFillColor(colors.HexColor(C_MUTED))
    c.setFont(f_reg, 7.0)
    c.drawString(x0, y0 + h + 3.3 * mm, "Static-only vs PriorBridge (N = 632; 5-seed)")

    sb_y = y0 + h - 8.2 * mm
    sb_h = 6.8 * mm
    total = 632.0
    # Strict semantic color unity: Only PB = P0 (coral), Only Static = P1 (blue), Both OK = P2[1] (teal)!
    segs = [
        ("Both OK", trans["both_correct"], pal["P2"][1]),
        ("Only PB", trans["only_pb"], pal["P0"]),
        ("Only Stat.", trans["only_static"], pal["P1"]),
        ("Both err.", trans["both_wrong"], C_GRAY_LIGHT),
    ]
    cur_x = x0
    for sname, cnt, scol in segs:
        sw = (cnt / total) * w
        c.setFillColor(colors.HexColor(scol))
        c.setStrokeColor(colors.HexColor(C_WHITE))
        c.setLineWidth(0.6)
        c.rect(cur_x, sb_y, sw, sb_h, fill=1, stroke=1)
        if sw > 13 * mm:
            # Teal P2[1] and Light Gray both have high luminance -> crisp dark text!
            c.setFillColor(colors.HexColor(C_DARK))
            c.setFont(f_bold, 7.0)
            c.drawCentredString(cur_x + sw / 2.0, sb_y + sb_h / 2.0 - 2.3, f"{cnt:.1f} ({cnt/total*100:.0f}%)")
        cur_x += sw

    col2_x = x0 + w * 0.50
    row1_y = sb_y - 4.0 * mm
    row2_y = sb_y - 7.6 * mm
    for (sname, cnt, scol), (lx, ly) in zip(segs, [(x0, row1_y), (col2_x, row1_y), (x0, row2_y), (col2_x, row2_y)]):
        c.setFillColor(colors.HexColor(scol))
        c.rect(lx, ly, 2.4 * mm, 2.2 * mm, fill=1, stroke=0)
        c.setFillColor(colors.HexColor(C_DARK))
        c.setFont(f_reg, 7.0)
        c.drawString(lx + 3.0 * mm, ly + 0.1 * mm, f"{sname}: {cnt:.1f}")

    sub_y0 = y0 + 0.4 * mm
    sub_h = row2_y - 6.8 * mm - sub_y0
    lab_w = 17.5 * mm
    bar_x0 = x0 + lab_w
    bar_w = w - lab_w - 4.5 * mm
    vmin, vmax = -3.8, 5.6

    def x_map(v: float) -> float:
        return bar_x0 + (v - vmin) / (vmax - vmin) * bar_w

    zx = x_map(0.0)
    c.setFillColor(colors.HexColor(C_DARK))
    c.setFont(f_bold, 7.0)
    c.drawString(x0, sub_y0 + sub_h + 1.0 * mm, "Net label flips/run (PB \u2212 Static; sum +0.4):")

    for tv in [-2, 0, 2, 4]:
        gx = x_map(tv)
        c.setStrokeColor(colors.HexColor(C_MUTED) if tv == 0 else colors.HexColor(C_GRID))
        c.setLineWidth(0.7 if tv == 0 else 0.45)
        c.line(gx, sub_y0, gx, sub_y0 + sub_h)
        c.setFillColor(colors.HexColor(C_MUTED))
        c.setFont(f_reg, 7.0)
        lbl = f"{tv:+d}".replace("-", "\u2212") if tv != 0 else "0"
        c.drawCentredString(gx, sub_y0 - 3.4 * mm, lbl)

    name_map = dict(zip(LABELS_RAW, LABELS_DISP))
    step = sub_h / len(flips)
    bh = step * 0.64
    for idx_f, r in enumerate(flips):
        cname = name_map[r["class"]]
        net = float(r["net_pb_minus_static_label_flips"])
        ry = sub_y0 + sub_h - (idx_f + 1) * step + (step - bh) / 2.0

        c.setFillColor(colors.HexColor(C_DARK))
        c.setFont(f_reg, 7.0)
        c.drawRightString(bar_x0 - 1.3 * mm, ry + bh / 2.0 - 2.3, cname)

        if abs(net) < 1e-9:
            c.setFillColor(colors.HexColor(C_GRAY_MID))
            c.rect(zx - 0.5, ry, 1.0, bh, fill=1, stroke=0)
            c.setFillColor(colors.HexColor(C_MUTED))
            c.setFont(f_reg, 7.0)
            c.drawString(zx + 1.4 * mm, ry + bh / 2.0 - 2.3, "0.0")
        else:
            bx1 = min(zx, x_map(net))
            bw = abs(x_map(net) - zx)
            # Strict semantic color unity: P0 favors PriorBridge, P1 favors Static-only!
            col = pal["P0"] if net > 0 else pal["P1"]
            c.setFillColor(colors.HexColor(col))
            c.rect(bx1, ry, bw, bh, fill=1, stroke=0)
            c.setFillColor(colors.HexColor(C_DARK))
            c.setFont(f_bold, 7.0)
            if net > 0:
                c.drawString(x_map(net) + 1.0 * mm, ry + bh / 2.0 - 2.3, fmt_signed(net, 1))
            else:
                c.drawRightString(x_map(net) - 1.0 * mm, ry + bh / 2.0 - 2.3, fmt_signed(net, 1))

    c.setFillColor(colors.HexColor(C_MUTED))
    c.setFont(f_ital, 7.0)
    c.drawCentredString(bar_x0 + bar_w / 2.0, sub_y0 - 7.0 * mm, "Net correct flips/run")


def main() -> None:
    args = figure_args(__doc__)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    pal = palette()
    fonts = register_fonts(args.font_dir)
    pc = load_per_class()
    closure_rows = load_closure()
    trans = load_transitions()
    flips = load_flips()

    W_MM, H_MM = 159.5, 134.0
    W, H = W_MM * mm, H_MM * mm
    pdf_path = out / "Figure4.pdf"
    png_path = out / "Figure4_preview.png"

    c = canvas.Canvas(str(pdf_path), pagesize=(W, H))
    c.setTitle("Figure 4 (P3 Palette) - Label-wise and sample-level test performance")
    c.setFillColor(colors.HexColor(C_WHITE))
    c.rect(0, 0, W, H, fill=1, stroke=0)

    draw_panel_a(c, 13.5 * mm, H - 56.5 * mm, 143.5 * mm, 41.0 * mm, pc, pal, fonts)
    draw_panel_b(c, 12.5 * mm, 10.5 * mm, 82.0 * mm, 47.0 * mm, closure_rows, pal, fonts)
    draw_panel_c(c, 98.5 * mm, 10.5 * mm, 58.5 * mm, 47.0 * mm, trans, flips, pal, fonts)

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

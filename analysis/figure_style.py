"""Shared export utilities for the two aggregate figures."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["Crack", "Spallation", "Efflorescence", "Exposed Bars", "Corrosion", "Background"]
SEEDS = list(range(43, 48))
WIDTH_PT = 166 * 72 / 25.4
_STYLE = json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8"))


def _normalized(triple):
    return tuple(c / 255 for c in triple)


def rgb(name):
    return _normalized(_STYLE[name])


def heatmap_stops():
    return [(x, _normalized(triple)) for x, triple in _STYLE["heatmap"]]


def arguments(description, argv):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--out",
        "--output-dir",
        type=Path,
        default=Path("outputs/figures"),
        help="Destination for PDF and PNG files (default: outputs/figures).",
    )
    parser.add_argument(
        "--svg", action="store_true", help="Also export vector SVG with editable text."
    )
    parser.add_argument(
        "--font-dir",
        type=Path,
        help="Optional local directory with Liberation Sans or Arial TTF files.",
    )
    return parser.parse_args(argv)


def select_font(directory=None):
    if directory is not None:
        files = sorted(
            f
            for f in directory.glob("*.ttf")
            if f.name.lower().startswith(("liberationsans", "arial"))
        )
        if not files:
            raise ValueError("No Liberation Sans or Arial .ttf files in the specified directory")
        for path in files:
            font_manager.fontManager.addfont(str(path))
    for name in ("Liberation Sans", "Arial", "DejaVu Sans"):
        try:
            font_manager.findfont(name, fallback_to_default=False)
            return name
        except ValueError:
            continue
    raise RuntimeError("Install Liberation Sans or restore the Matplotlib fonts")


def canvas(height):
    fig = Figure(figsize=(WIDTH_PT / 72, height / 72), dpi=144)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH_PT), ylim=(height, 0))
    ax.set_axis_off()
    return fig, ax


def export(args, number, title, draw):
    """Write vector output and a 600 dpi rendering of that same PDF page."""
    import pypdfium2 as pdfium

    family = select_font(args.font_dir)
    args.out.mkdir(exist_ok=True, parents=True)
    base = args.out / f"Figure{number}"
    settings = {
        "font.family": family,
        "font.size": 8.2,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": f"priorbridge{number}",
        "axes.unicode_minus": True,
        "savefig.facecolor": "white",
        "mathtext.fontset": "stixsans",
        "lines.solid_capstyle": "butt",
        "lines.solid_joinstyle": "round",
        "savefig.bbox": None,
    }
    with mpl.rc_context(settings):
        figure = draw()
        if family == "DejaVu Sans":
            # This fallback has wider glyphs than the original font.
            for label in figure.axes[0].texts:
                label.set_fontsize(label.get_fontsize() * 0.86)
        figure.savefig(
            base.with_suffix(".pdf"),
            metadata={"Title": title, "ModDate": None, "CreationDate": None},
        )
        if args.svg:
            figure.savefig(base.with_suffix(".svg"), metadata={"Date": None})
        figure.clear()
    with pdfium.PdfDocument(str(base.with_suffix(".pdf"))) as doc:
        page = doc[0]
        bitmap = page.render(scale=600 / 72)
        bitmap.to_pil().save(base.with_suffix(".png"), dpi=(600, 600))
    print(f"Figure {number} ({family}, 166 mm) written to {args.out}")

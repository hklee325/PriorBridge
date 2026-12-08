"""Resources for the two submission figures; font files are supplied by the user."""
import argparse
import json
import os
from functools import lru_cache
from pathlib import Path

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

RESULTS = Path(__file__).resolve().parents[1] / "results"


@lru_cache(maxsize=1)
def palette():
    return json.loads(Path(__file__).with_name("figure_style.json").read_text(encoding="utf-8"))


def figure_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--out", type=Path, default=Path("outputs/figures"))
    parser.add_argument("--font-dir", type=Path, help="Directory of Arial or Liberation Sans TTF files.")
    return parser.parse_args()


def register_fonts(font_dir):
    directories = [font_dir] if font_dir else []
    if not font_dir:
        if "WINDIR" in os.environ:
            directories.append(Path(os.environ["WINDIR"]) / "Fonts")
        directories.extend([Path("/usr/share/fonts/truetype/liberation2"),
                            Path("/usr/share/fonts/truetype/liberation"),
                            Path("/Library/Fonts")])
    names = ("FigureRegular", "FigureBold", "FigureItalic")
    for directory in directories:
        for files in (("arial.ttf", "arialbd.ttf", "ariali.ttf"),
                      ("Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf"),
                      ("LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf", "LiberationSans-Italic.ttf")):
            if all((directory / file).is_file() for file in files):
                for name, file in zip(names, files):
                    pdfmetrics.registerFont(TTFont(name, str(directory / file)))
                return names
    raise FileNotFoundError("Supply --font-dir containing Arial or Liberation Sans regular, bold and italic TTFs.")

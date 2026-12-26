"""Colours, fonts and the page layout that the charts and films share. Not a script of its own."""

import argparse
import pathlib

import render_data as data

BACKGROUND, INK, MUTED = "#0e1013", "#f2f2f0", "#a3a3a0"
TRACK_A, TRACK_B = "#e8743b", "#4a94ea"

# The published pictures use Helvetica Neue, which comes with macOS. Other systems take the first font of the list
# that they have; the text then runs a little wider or narrower.
NORMAL_FONTS = [("/System/Library/Fonts/HelveticaNeue.ttc", 0), ("LiberationSans-Regular.ttf", 0), ("arial.ttf", 0)]
BOLD_FONTS = [("/System/Library/Fonts/HelveticaNeue.ttc", 1), ("LiberationSans-Bold.ttf", 0), ("arialbd.ttf", 0)]


def font(size, bold=False):
    """A font for Pillow, size in pixels."""
    from PIL import ImageFont

    for file, face in BOLD_FONTS if bold else NORMAL_FONTS:
        try:
            return ImageFont.truetype(file, size, index=face)
        except OSError:
            continue
    return ImageFont.load_default(size)


def chart_options(docstring):
    """The options of the chart scripts: --out, the folder for the picture."""
    parser = argparse.ArgumentParser(description=docstring.split("\n")[0])
    parser.add_argument("--out", type=pathlib.Path, default=data.OUT / "charts", help="folder for the picture")
    return parser


def chart_page(title, subtitle, title_size=31, title_height=0.925, subtitle_size=20, subtitle_height=0.877):
    """A dark matplotlib page of 1600 x 900 pixels with a title and a line below it. Places are shares of the page."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.font_manager import fontManager
    from matplotlib.pyplot import figure

    installed = {entry.name for entry in fontManager.ttflist}
    first_font = [name for name in ("Helvetica Neue", "Liberation Sans", "Arial") if name in installed][:1]
    matplotlib.rcParams.update(
        {
            "font.sans-serif": [*first_font, "DejaVu Sans"],
            "font.size": 17,
            "figure.facecolor": BACKGROUND,
            "axes.facecolor": BACKGROUND,
            "savefig.facecolor": BACKGROUND,
            "text.color": INK,
            "axes.edgecolor": "#3a3d42",
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    )
    page = figure(figsize=(16, 9), dpi=100)
    page.text(0.05, title_height, title, size=title_size, weight="bold")
    page.text(0.05, subtitle_height, subtitle, size=subtitle_size, color=MUTED)
    return page


def save_chart(page, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    page.savefig(folder / name, metadata={"Software": None})
    print("written:", folder / name)

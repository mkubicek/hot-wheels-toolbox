"""Colours, fonts and page layout that the charts in this folder share. Not a script of its own."""

import meshes

BACKGROUND, PANEL, GRID = "#0e1013", "#15181d", "#262a30"
INK, MUTED, FAINT = "#f2f2f0", "#a3a3a0", "#8d9198"
TRACK = {"A": "#e8743b", "B": "#4a94ea"}
SCAN, PHOTO = "#9085e9", "#199e70"  # models from LiDAR and from photos


def page(title, subtitle):
    """A dark matplotlib page of 1600 x 900 pixels with a title and a line below it."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.font_manager import fontManager
    from matplotlib.pyplot import figure

    # Helvetica Neue comes with macOS. Other systems take the first font of the list that they have.
    installed = {entry.name for entry in fontManager.ttflist}
    first_font = [name for name in ("Helvetica Neue", "Liberation Sans", "Arial") if name in installed][:1]
    matplotlib.rcParams.update({"font.sans-serif": [*first_font, "DejaVu Sans"], "font.size": 17})
    matplotlib.rcParams.update({"text.color": INK, "axes.labelcolor": MUTED})
    sheet = figure(figsize=(16, 9), dpi=100, facecolor=BACKGROUND)
    sheet.text(0.04, 0.925, title, size=31, weight="bold")
    sheet.text(0.04, 0.88, subtitle, size=19, color=MUTED)
    return sheet


def plain_axes(sheet, place, colour=BACKGROUND):
    """A drawing area without frame and tick marks. `place`: left, bottom, width, height as shares of the page."""
    axes = sheet.add_axes(place, facecolor=colour)
    axes.spines[:].set_visible(False)
    axes.tick_params(colors=MUTED, length=0, pad=8)
    return axes


def save(sheet, name):
    meshes.OUT.mkdir(parents=True, exist_ok=True)
    sheet.savefig(meshes.OUT / name, metadata={"Software": None})
    print("written:", (meshes.OUT / name).relative_to(meshes.REPO))

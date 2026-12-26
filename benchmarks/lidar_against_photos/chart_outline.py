# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=2"]
# ///
"""Chart: how well photo meshes and phone scans fit eight photos that no model was made from.

    uv run benchmarks/lidar_against_photos/chart_outline.py

Input    results/outline_test.csv, written by outline_test.py from private photos
Output   out/benchmarks/lidar_against_photos/outline_test.png, 1600 x 900 pixels
Time     2 seconds
"""

import charts
import meshes

MODELS = (("photo mesh", charts.PHOTO), ("whole-toy scan", charts.SCAN))
DIRECTIONS = (
    ("outline_to_model_median_mm", "from the real outline to the model"),
    ("model_to_outline_median_mm", "from the model to the real outline"),
)


def main():
    rows = meshes.read_rows("outline_test.csv")
    photos = list(dict.fromkeys(row["photo"] for row in rows))  # 1 to 4 track A, 5 to 8 track B, all
    row_of = {row["photo"]: row for row in rows}
    places = {photo: number + (number > 3) * 0.6 + (number > 7) * 0.6 for number, photo in enumerate(photos)}

    title = "Photo meshes fit unused photos two to three times better"
    subtitle = (
        "Middle distance between the outline of the toy in a photo and the outline of a 3D model. Smaller is better."
    )
    sheet = charts.page(title, subtitle)
    for column, (key, heading) in enumerate(DIRECTIONS):
        axes = charts.plain_axes(sheet, [0.2 + 0.4 * column, 0.2, 0.35, 0.56])
        axes.set(xlim=(0, 5), ylim=(max(places.values()) + 0.6, -0.6), xticks=range(6))
        axes.set_xticklabels([str(tick) for tick in range(5)] + ["5 mm"])
        axes.set_yticks(list(places.values()), [""] * len(places))
        axes.grid(axis="x", color=charts.GRID, lw=1)
        axes.set_axisbelow(True)
        axes.text(0, -1.15, heading, size=20, weight="bold")
        for photo, height in places.items():
            values = {row["model"]: float(row[key]) for row in rows if row["photo"] == photo}
            is_sum = photo == "all photos"
            ends = [values[model] for model, _ in MODELS]
            axes.plot(ends, [height, height], color=charts.FAINT, lw=1.5, alpha=0.6, zorder=2)
            for model, colour in MODELS:
                look = dict(color=colour, ms=17 if is_sum else 12, mec=charts.BACKGROUND, mew=2, zorder=3)
                axes.plot(values[model], height, "o", **look)
                if is_sum:
                    side = dict(ha="right", x=values[model] - 0.14) if model == "photo mesh" else dict(x=ends[1] + 0.14)
                    axes.text(y=height, s=f"{values[model]:.2f}", va="center", size=20, weight="bold", **side)
            if column == 0:
                track = {"A": "track A", "B": "track B", "both": ""}[row_of[photo]["track"]]
                name = "all 8 photos" if is_sum else f"{track}, photo {photo[-1]}"
                bold = dict(color=charts.INK, weight="bold", size=19) if is_sum else dict(color=charts.MUTED, size=17)
                axes.text(-0.2, height, name, ha="right", va="center", **bold)

    key = sheet.add_axes([0.2, 0.105, 0.75, 0.05], xlim=(0, 75), ylim=(0, 1))
    key.axis("off")
    for left, (model, colour) in zip((0.8, 15), MODELS):
        key.plot(left, 0.5, "o", color=colour, ms=12)
        key.text(left + 1.2, 0.5, model, va="center", size=18)
    note = "Every model is seen from its own best camera, so this tests the shape and not the size. "
    note += "The app may have made the scans from photos, without LiDAR."
    sheet.text(0.04, 0.05, note, size=15.5, color=charts.MUTED)
    charts.save(sheet, "outline_test.png")


if __name__ == "__main__":
    main()

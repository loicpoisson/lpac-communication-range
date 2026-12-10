"""Draw the two tables of the Medium post as images, since Medium does not render Markdown tables.

    python medium/make_tables.py     # writes medium/figures/table1_anomaly.png and table2_variants.png

The values are copied from the tables of medium/draft_v3.md (40 new environments, cost divided by
the clairvoyant CVT, episode mean); keep both in step when either changes.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
RANGES = ["128 m", "256 m", "512 m", "768 m", "1024 m"]
# Okabe-Ito colours of medium/make_figures.py, one per entity.
C = {"published": "#D55E00", "fixed": "#0072B2", "v4": "#009E73", "cvt": "#7f7f7f",
     "lpac256": "#CC79A7", "v4_128": "#56B4E9"}


def draw(path: Path, title: str, rows: list[tuple[str, str, list[str]]], bold_rows=(), bold_cells=(), note=""):
    """Render ``rows`` = (label, colour, five values) as a clean table image.

    ``bold_rows`` are row indices printed in bold; ``bold_cells`` are (row, column) pairs.
    """
    fig, ax = plt.subplots(figsize=(11, 0.42 * (len(rows) + 1)))
    ax.axis("off")
    # The row label is the first column, so that the table fills the axes exactly (bbox).
    table = ax.table(cellText=[[label, *values] for label, _, values in rows], colLabels=["", *RANGES],
                     colWidths=[0.46] + [0.108] * len(RANGES), cellLoc="center", bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#dddddd")
        cell.set_linewidth(0.8)
        if r == 0:  # header
            cell.set_text_props(fontweight="bold", color="#333333")
            cell.set_facecolor("#f2f2f2")
            continue
        label, colour, _ = rows[r - 1]
        if c == 0:  # row label, in the entity's colour
            cell.set_text_props(color=colour, fontweight="bold", ha="left")
            cell.PAD = 0.03
        elif (r - 1) in bold_rows or (r - 1, c - 1) in bold_cells:
            cell.get_text().set_fontweight("bold")
    ax.set_title(title, loc="left", fontweight="bold", fontsize=12.5, pad=10)
    if note:
        ax.text(0, -0.06, note, transform=ax.transAxes, fontsize=9, color="#555555", ha="left", va="top")
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path)


def main() -> None:
    draw(OUT / "table1_anomaly.png",
         "LPAC as released: best at 256 m, then the cost rises sharply",
         [("LPAC, 40 new environments", C["published"], ["1.96", "1.70", "2.87", "–", "6.15"]),
          ("LPAC, 11 released environments", C["published"], ["1.98", "1.69", "2.77", "4.52", "5.22"]),
          ("Centralized CVT, 40 new environments", C["cvt"], ["2.33", "2.33", "2.33", "2.33", "2.33"])],
         bold_cells=((0, 1), (0, 4), (1, 1), (1, 4)),
         note="Coverage cost divided by the clairvoyant CVT's, averaged over a 600-step episode. Lower is better. "
              "– : 768 m was not run on the 40 new environments.")
    draw(OUT / "table2_variants.png",
         "Fixes and variants across communication ranges (40 new environments)",
         [("LPAC as released", C["published"], ["1.96", "1.70", "2.87", "–", "6.15"]),
          ("Same weights, fixed 256 m map (Fix 1)", C["fixed"], ["1.89", "1.70", "1.71", "1.73", "1.77"]),
          ("LPAC retrained at 256 m (3 seeds)", C["lpac256"], ["2.38", "1.87", "1.79", "2.02", "2.37"]),
          ("V4, trained at 128 m (3 seeds)", C["v4_128"], ["2.05", "1.87", "1.90", "1.90", "1.90"]),
          ("V4, trained on mixed ranges (6 seeds)", C["v4"], ["2.13", "1.87", "1.80", "1.81", "1.81"])],
         bold_cells=((0, 1), (1, 0), (1, 1), (1, 2), (1, 3), (1, 4)),  # best of each column (tie at 256 m)
         note="Coverage cost divided by the clairvoyant CVT's, mean over training seeds. Lower is better; "
              "bold: best of each column. – : not run.")


if __name__ == "__main__":
    main()

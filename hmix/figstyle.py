"""Wspólny styl rysunków artykułu.

Rysunki w docelowym rozmiarze: szerokość tekstu 166 mm (elsarticle preprint, 12 pt), czcionka
9 pt (STIX, zgodna krojem z rysunkami autorskimi w Times), panele w układzie kolumnowym:
kolumny = cele (smooth | discontinuous), wiersze = wielkości.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEXTWIDTH = 166.0 / 25.4          # cale
CASE_TITLE = {"smooth": "smooth target", "step": "discontinuous target", "rect2": "unattainable target"}
PSTAR_STYLE = dict(color="0.6", lw=2.4, solid_capstyle="butt")
COL = {"lbfgsb": "C0", "mma": "C3", "none": "C0", "H1": "C2", "TV": "C1", "L2": "C4",
       "noisy": "C3", "pwc": "C1", "pwl": "C4"}


def setup():
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.linewidth": 0.6, "lines.linewidth": 1.1, "lines.markersize": 3.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "legend.frameon": False, "legend.handlelength": 2.2,
        "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.4,
        "axes.formatter.use_mathtext": True,
        "pdf.fonttype": 42,
    })
    return plt


def panel_title(ax, k, text):
    ax.set_title("(%s) %s" % ("abcdefghij"[k], text), loc="left", pad=3)


def figure(nrows, ncols, height_per_row=1.85, **kw):
    """Rysunek na szerokość tekstu; wysokość ~ liczba wierszy (cale na wiersz)."""
    fig, ax = plt.subplots(nrows, ncols, figsize=(TEXTWIDTH, height_per_row * nrows + 0.35),
                           layout="constrained", squeeze=False, **kw)
    return fig, ax

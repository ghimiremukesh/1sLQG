"""Visual conventions shared by the ICML vector figures, in printer's points."""

BLUE, RED = "#2166ac", "#b2182b"
INK, GREY = "#161616", "#555555"
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "axes.titleweight": "bold",
    "axes.titlesize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.55,
    "axes.labelpad": 2,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "legend.frameon": False,
    "legend.fontsize": 7,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "mathtext.fontset": "custom",
    "mathtext.rm": "sans",
    "mathtext.it": "sans:italic",
    "mathtext.bf": "sans:bold",
    "mathtext.cal": "stixgeneral",
}


def panel(fig, x, y, letter, title):
    """Align the heading to the panel margin, including the y labels."""
    fig.text(x, y, letter, size=10, weight="bold", va="baseline")
    fig.text(
        x + 12 / (72 * fig.get_figwidth()),
        y,
        title,
        size=8.5,
        weight="bold",
        va="baseline",
    )

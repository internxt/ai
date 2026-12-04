"""Colors and style shared by all the charts."""
import matplotlib

matplotlib.use("Agg")                     # save images without opening windows
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

BLUE, ORANGE = "#257de0", "#f47230"
INK, SOFT_INK, GRID = "#191919", "#666666", "#e4e4e4"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0a2a58"])
DIVERGING = LinearSegmentedColormap.from_list("blue_red", ["#257de0", "#efefef", "#ec4647"])

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 140,
    "font.size": 9, "text.color": INK, "axes.labelcolor": SOFT_INK,
    "axes.titlesize": 10, "axes.titlecolor": INK, "axes.edgecolor": GRID,
    "xtick.color": SOFT_INK, "ytick.color": SOFT_INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2,
})

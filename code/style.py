import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, DBLUE, ORANGE, GREY, BLACK = "#2E75B6", "#1F4E79", "#C8601F", "#8A96A3", "#222222"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#5F6B77", "axes.labelcolor": "#222222", "xtick.color": "#5F6B77",
                     "ytick.color": "#5F6B77", "axes.grid": True, "grid.color": "#E7EAEE", "grid.linewidth": 0.8,
                     "lines.linewidth": 2, "legend.frameon": False, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})

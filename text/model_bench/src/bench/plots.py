import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY, INK, MUTED, GRID = "#9c9c9c", "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False, "lines.linewidth": 2, "lines.solid_capstyle": "round",
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
})


def comma(x, _=None, decimals=None):
    text = f"{x:g}" if decimals is None else f"{x:.{decimals}f}"
    return text.replace(".", ",").replace("-", "−")


def _finish(fig, path):
    for ax in fig.axes:
        ax.xaxis.set_major_formatter(FuncFormatter(comma))
    fig.savefig(path)
    plt.close(fig)


def pareto(points, path):
    frontier = [p for p in points if not any(
        (q["latencia"] <= p["latencia"] and q["f1"] >= p["f1"]) and (q["latencia"], q["f1"]) != (p["latencia"], p["f1"])
        for q in points)]
    fig, ax = plt.subplots(figsize=(7, 4))
    line = sorted(frontier, key=lambda p: p["latencia"])
    ax.plot([p["latencia"] for p in line], [p["f1"] for p in line], color=GREY, linewidth=1.2, zorder=1,
            label="Frontera de Pareto")
    for p in points:
        ax.scatter(p["latencia"], p["f1"], s=90, zorder=3, color=p["color"], edgecolor="white", linewidth=1.5,
                   marker="o" if p["variante"] == "fp32" else "s")
        ax.annotate(f"{p['modelo']} {p['variante']}", (p["latencia"], p["f1"]), xytext=(0, 10), zorder=4,
                    textcoords="offset points", ha="center", color=INK, fontsize=9,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.margins(x=0.25)
    middle, half = np.mean([min(p["f1"] for p in points), max(p["f1"] for p in points)]), 0.03
    half = max(half, 0.75 * (max(p["f1"] for p in points) - min(p["f1"] for p in points)))
    ax.set_ylim(middle - half, middle + half)
    ax.set(xlabel="Latencia p95 en CPU por mensaje (ms)", ylabel="F1 macro en test",
           title="Calidad frente a latencia (arriba a la izquierda es mejor)")
    ax.yaxis.set_major_formatter(FuncFormatter(comma))
    _finish(fig, path)
    return frontier


def calibration(models, path):
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 4), squeeze=False, sharey=True)
    for ax, (label, tables) in zip(axes[0], models.items()):
        ax.plot([0, 1], [0, 1], color=GRID, linewidth=1.5, zorder=1)
        for key, color, name in (("sin_ajustar", GREY, "Sin ajustar"),
                                 ("con_temperatura", PALETTE[0], "Con temperature scaling")):
            table = tables[key]
            ax.plot([r["p"] for r in table], [r["frecuencia"] for r in table], color=color, label=name, zorder=2)
            ax.scatter([r["p"] for r in table], [r["frecuencia"] for r in table], color=color, edgecolor="white",
                       linewidth=1, zorder=3, s=[25 + 200 * r["n"] / sum(t["n"] for t in table) for r in table])
        ax.set(title=label, xlabel="Probabilidad predicha", xlim=(0, 1), ylim=(0, 1), aspect="equal")
        ax.yaxis.set_major_formatter(FuncFormatter(comma))
    axes[0, 0].set_ylabel("Frecuencia observada")
    axes[0, 0].legend(loc="upper left", fontsize=9)
    _finish(fig, path)


def deletion_curves(models, method_labels, path):
    rows = (("comprehensiveness", "Caída al quitar las palabras (más alta es mejor)"),
            ("sufficiency", "Caída al dejar solo esas palabras (más baja es mejor)"))
    fig, axes = plt.subplots(2, len(models), figsize=(5.2 * len(models), 7.4), squeeze=False, sharex=True, sharey="row")
    for col, (label, data) in enumerate(models.items()):
        for row, (metric, ylabel) in enumerate(rows):
            ax = axes[row, col]
            hue = iter(PALETTE)
            for method, name in method_labels.items():
                color = GREY if method == "aleatoria" else next(hue)
                curve = data[metric][method]
                ks = sorted(curve)
                ax.plot(ks, [curve[k] for k in ks], color=color, marker="o", markersize=5, markeredgecolor="white",
                        markeredgewidth=0.8, label=name)
            ax.axhline(0, color=GRID, linewidth=1.2, zorder=0)
            ax.yaxis.set_major_formatter(FuncFormatter(comma))
            if row == 0:
                ax.set_title(label)
            else:
                ax.set_xlabel("% de palabras mejor puntuadas")
            if col == 0:
                ax.set_ylabel(ylabel, fontsize=9)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncols=min(3, len(names)), bbox_to_anchor=(0.5, 1.02), fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _finish(fig, path)


def grouped_bars(categories, series, path, xlabel, title, decimals=1, reference=None):
    n, height = len(series), 0.62 / len(series)
    fig, ax = plt.subplots(figsize=(7.4, 1.0 + len(categories) * max(0.38, 0.24 * n)))
    base = np.arange(len(categories))[::-1]
    span = max(1e-9, max(max(v) for _, _, v in series) - min(0, min(min(v) for _, _, v in series)))
    for i, (label, color, values) in enumerate(series):
        y = base + (n - 1) / 2 * height - i * height
        ax.barh(y, values, height=height * 0.9, color=color, label=label)
        for yy, v in zip(y, values):
            ax.text(v + (0.01 if v >= 0 else -0.01) * span, yy, comma(v, decimals=decimals), va="center",
                    ha="left" if v >= 0 else "right", fontsize=8.5, color=MUTED)
    ax.set_yticks(base, categories, color=INK)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    if reference:
        ax.axvline(reference[0], color=MUTED, linewidth=1)
        ax.text(reference[0], len(categories) - 0.45, f" {reference[1]}", color=MUTED, fontsize=8.5, va="bottom")
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.1)
    ax.set_xlabel(xlabel)
    ax.set_title(title, pad=18 if reference else 8)
    if n > 1:
        ax.legend(loc="lower right", fontsize=9)
    _finish(fig, path)

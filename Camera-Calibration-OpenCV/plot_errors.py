"""Plot held-out errors in a common photo order, with a log-scaled y axis."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_errors(rows, path):
    rows = sorted(rows, key=lambda row: float(row["kept_default"]))
    x = np.arange(1, len(rows) + 1)
    y = np.array([[float(row[key]) for row in rows]
                  for key in ("kept_default", "kept_rational")])
    if np.any(y <= 0):
        raise ValueError("Logarithmic plot requires positive RMS errors")
    colors = ["#9A410B", "#09636A"]
    dark = "#142E40"
    muted = "#455E6C"
    fig = plt.figure(figsize=(11.4, 6.35), dpi=150, facecolor="white")
    ax = fig.add_axes([0.10, 0.21, 0.86, 0.55])
    fig.text(.042, .923, f"Reprojection error on {len(rows)} new photos",
             fontsize=23, weight="bold", color=dark)
    fig.text(.043, .85, "Each vertical line connects two scores for the same photo.", fontsize=13, color=muted)
    ax.set_yscale("log")
    ax.set_ylim(.12, 68)
    ticks = [.2, .5, 1, 2, 5, 10, 20, 50]
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.set_ylabel("RMS error (pixels, log scale)", fontsize=12, labelpad=9, color=dark)
    ax.set_xticks([1, 25, 50, 75, 100, 125, len(rows)])
    ax.set_xlim(-1, len(rows) + 2)
    ax.minorticks_off()
    ax.grid(axis="y", color="#D8E2E5", lw=.75)
    ax.tick_params(axis="both", length=0, pad=6, colors=muted, labelsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.vlines(x, y[0], y[1], color="#B9C8CE", linewidth=.8, zorder=1)
    for i, (label, symbol) in enumerate([("Standard", "o"), ("Rational", "s")]):
        ax.scatter(x, y[i], s=17, marker=symbol, color=colors[i], edgecolors="none", zorder=2 + i)
        x0 = 0.05 + .425 * i
        ax.scatter([x0], [.91], marker=symbol, s=56, transform=ax.transAxes, color=colors[i])
        ax.text(x0 + .021, .91, f"{label} median  {np.median(y[i]):.2f} px",
                transform=ax.transAxes, fontsize=12, weight="bold", color=colors[i], va="center",
                bbox=dict(facecolor="white", edgecolor="none", pad=2.8))
    ax.set_xlabel("Photos ordered by standard model error", color=dark, fontsize=12, labelpad=8)
    fig.text(.043, .028, "LearnOpenCV   /   270 corners scored per photo   /   Data by Han, Cai and Wu, Zenodo 16728769, CC BY 4.0",
             fontsize=9.5, color=muted)
    fig.savefig(path, metadata={"Title": "GoPro held-out reprojection error",
               "Description": "Measurements by Minakshi Das and Satya Mallick. Source photos by Yuqi Han, Qi Cai and Yuanxin Wu, https://doi.org/10.5281/zenodo.16728769, https://creativecommons.org/licenses/by/4.0/."})
    plt.close(fig)

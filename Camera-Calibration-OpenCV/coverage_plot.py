"""Explore coverage after scoring all the held-out boards. No views are dropped."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from calibration import SIZE, OUTLIER, compare_models, evaluate, load_points, save_csv


def coverage(fit, tests, scores, center=None):
    # Use the same simple reference point for all models and images.
    if center is None:
        center = np.array(SIZE) / 2

    def farthest(points):
        return float(np.linalg.norm(points.reshape(-1, 2) - center, axis=1).max())

    limit = max(farthest(pts) for name, pts in fit.items() if name != OUTLIER)
    rows = [dict(score, radius_px=farthest(tests[score["file"]])) for score in scores]
    rows.sort(key=lambda r: r["radius_px"], reverse=True)
    outside = [r for r in rows if r["radius_px"] > limit]
    # Each view has 270 scored points. Their common weight cancels out.
    share = sum(r["kept_default"]**2 for r in outside) / sum(r["kept_default"]**2 for r in rows)
    return limit, rows, outside, share


def draw(fit, tests, scores, output):
    limit, rows, outside, share = coverage(fit, tests, scores)
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    save_csv(output / "coverage.csv", rows)
    print(f"Farthest fit corner {limit:.1f} px from image center.")
    print("Test views that reach farther", [r["file"] for r in outside])
    print(f"Their share of standard model squared error is {share:.2%}.")
    # Plot measured pixel locations only. A circle indicates the largest
    # observed radius. It does not imply uniform coverage inside the circle.
    cloud = np.vstack([v for k, v in fit.items() if k != OUTLIER]).reshape(-1, 2)
    far = rows[0]
    board = tests[far["file"]].reshape(-1, 2)
    w, h = SIZE
    center = np.array(SIZE) / 2
    ink, teal, orange = "#102e42", "#176162", "#bb3f0b"
    fig = plt.figure(figsize=(11.2, 6.7), dpi=150, facecolor="white")
    fig.text(.035, .912, "Where did the checkerboard reach?", color=ink, fontsize=23, weight="bold")
    ax = fig.add_axes([.037, .128, .575, .721])
    ax.set_facecolor("#F5F9FA")
    ax.scatter(*cloud.T, color=teal, s=1.55, linewidths=0, alpha=.52)
    ax.scatter(*board.T, color=orange, s=6.5, linewidths=.28, edgecolors="white", zorder=4)
    ax.add_patch(Circle(center, limit, fill=False, linewidth=1.7,
                        linestyle=(0, (4, 3)), color=ink, zorder=5))
    ax.plot(*center, marker="+", markersize=14, markeredgewidth=4.5, color="white", zorder=6)
    ax.plot(*center, marker="+", markersize=14, markeredgewidth=2, color=ink, zorder=7)
    ax.set(xlim=(0, w), ylim=(h, 0), xticks=[], yticks=[], aspect="equal")
    for spine in ax.spines.values():
        spine.set_color("#829AA3")
        spine.set_linewidth(.85)
    x = .645
    fig.text(x, .798, "39 calibration photos", fontsize=16, weight="bold", color=teal)
    fig.text(x, .741, f"{len(cloud):,} detected corners", fontsize=13, color=ink)
    fig.text(x, .673, "The dashed circle marks the", fontsize=12.5, color=ink)
    fig.text(x, .626, "farthest corner from the center", fontsize=12.5, color=ink)
    fig.text(x, .556, f"{limit:,.0f} px", fontsize=20, color=teal, weight="bold")
    number = far["file"].split("(")[1].split(")")[0]
    fig.text(x, .438, f"Test photo {number}", fontsize=16, weight="bold", color=orange)
    fig.text(x, .381, f"{len(board)} detected corners", fontsize=13, color=ink)
    fig.text(x, .313, "Its farthest corner reaches", fontsize=12.5, color=ink)
    fig.text(x, .242, f"{far['radius_px']:,.0f} px", fontsize=20, color=orange, weight="bold")
    fig.text(x, .14, f"Image size   {w:,} × {h:,} px", fontsize=12, color="#415a69")
    fig.text(.037, .044, "LearnOpenCV    /    Measured image coordinates    /    Data by Han, Cai and Wu, Zenodo 16728769, CC BY 4.0",
             fontsize=9.5, color="#415a69")
    fig.savefig(output / "corner-coverage.png", metadata={
        "Title": "Checkerboard positions in the GoPro image",
        "Description": "Measured and plotted by Minakshi Das and Satya Mallick using photos by Yuqi Han, Qi Cai and Yuanxin Wu, https://doi.org/10.5281/zenodo.16728769, https://creativecommons.org/licenses/by/4.0/."})
    plt.close(fig)
    (output / "CREDITS.md").write_text(
        Path(__file__).with_name("CREDITS.md").read_text(encoding="utf-8"), encoding="utf-8")


if __name__ == "__main__":
    fit, tests = load_points()
    draw(fit, tests, evaluate(compare_models(fit), tests), "output")

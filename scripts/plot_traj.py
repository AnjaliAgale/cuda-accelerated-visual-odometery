"""Top-down (x-z) trajectory of ground truth vs one or more runs, plus position error vs distance.

    python scripts/plot_traj.py results/syn_cpu results/syn_cuda --out traj_compare.png
    python scripts/plot_traj.py results/bench_<stamp>/seq90_*  --title "Synthetic 90"
Each argument is a vo_run output folder (traj_est.txt, optional traj_gt.txt).
"""
import argparse
import glob
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vo_common as vc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="traj_compare.png")
    ap.add_argument("--title", default="")
    ap.add_argument("--no-gt", action="store_true",
                    help="plot only the odometry path (no ground truth, no error panel)")
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = []
    for pat in a.runs:
        runs += [d for d in glob.glob(pat) if os.path.exists(os.path.join(d, "traj_est.txt"))]
    if not runs:
        sys.exit("no run folders with traj_est.txt")

    if a.no_gt:
        plot_odometry_only(plt, runs, a)
        return

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1.1, 1]})
    gt = None
    for d in runs:
        g = os.path.join(d, "traj_gt.txt")
        if os.path.exists(g):
            gt = vc.load_traj(g)
            break
    if gt:
        ax.plot([p[0] for p in gt], [p[2] for p in gt], color=vc.GT_COLOUR, lw=2, ls="--", label="ground truth")

    for d in runs:
        est = vc.load_traj(os.path.join(d, "traj_est.txt"))
        lab = os.path.basename(os.path.normpath(d))
        c = vc.colour(d)
        ax.plot([p[0] for p in est], [p[2] for p in est], color=c, lw=2, label=lab)
        if gt and len(gt) == len(est):
            dist, err, acc = [], [], 0.0
            for i, (g, e) in enumerate(zip(gt, est)):
                if i:
                    acc += math.dist(gt[i - 1], g)
                dist.append(acc)
                err.append(math.dist(g, e))
            ax2.plot(dist, err, color=c, lw=2, label=lab)

    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x [m]", color=vc.INK_SECONDARY)
    ax.set_ylabel("z [m]", color=vc.INK_SECONDARY)
    ax.set_title("Trajectory (top view)", loc="left", fontsize=11)
    ax2.set_xlabel("distance travelled [m]", color=vc.INK_SECONDARY)
    ax2.set_ylabel("position error [m]", color=vc.INK_SECONDARY)
    ax2.set_title("Position error vs distance (no alignment)", loc="left", fontsize=11)
    for x in (ax, ax2):
        vc.style_axes(x)
    if len(runs) + (1 if gt else 0) >= 2:
        ax.legend(frameon=False, fontsize=9)
    if a.title:
        fig.suptitle(a.title, x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
    print("wrote", a.out)


def plot_odometry_only(plt, runs, a):
    """The path as the camera itself measured it: no GPS / ground truth anywhere."""
    fig, ax = plt.subplots(figsize=(7, 6.5))
    for d in runs:
        est = vc.load_traj(os.path.join(d, "traj_est.txt"))
        length = sum(math.dist(est[i - 1], est[i]) for i in range(1, len(est)))
        c = vc.colour(d)
        lab = f"{os.path.basename(os.path.normpath(d))} ({length:.0f} m, {len(est)} frames)"
        ax.plot([p[0] for p in est], [p[2] for p in est], color=c, lw=2, label=lab)
        ax.scatter([est[0][0]], [est[0][2]], color=c, marker="o", s=50, zorder=3)
        ax.scatter([est[-1][0]], [est[-1][2]], color=c, marker="s", s=50, zorder=3)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x [m]", color=vc.INK_SECONDARY)
    ax.set_ylabel("z [m] (forward)", color=vc.INK_SECONDARY)
    ax.set_title("Path from visual odometry only (no GPS)  ●  start   ■  end", loc="left", fontsize=11)
    vc.style_axes(ax)
    ax.legend(frameon=False, fontsize=9)
    if a.title:
        fig.suptitle(a.title, x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

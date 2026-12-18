"""Timing plots for one or more vo_run output folders.

    python scripts/plot_timings.py results/syn_cpu results/syn_cuda --out timings.png
Left: mean ms per stage (stacked bar per run). Right: per-frame total ms over the sequence.
"""
import argparse
import glob
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vo_common as vc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="timings.png")
    ap.add_argument("--title", default="")
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = []
    for pat in a.runs:
        runs += [d for d in glob.glob(pat) if os.path.exists(os.path.join(d, "timings.csv"))]
    if not runs:
        sys.exit("no run folders with timings.csv")

    data = {}
    for d in runs:
        names, rows = vc.load_timings(os.path.join(d, "timings.csv"))
        data[d] = (names, rows)

    group_colours = {g: vc.SERIES[i] for i, (g, _s) in enumerate(vc.STAGE_GROUPS)}

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1, 1.3]})
    labels = [os.path.basename(os.path.normpath(d)) for d in runs]
    seen = set()
    for i, d in enumerate(runs):
        _names, rows = data[d]
        groups = [vc.group_ms(r) for r in rows]
        bottom = 0.0
        for g, _stages in vc.STAGE_GROUPS:
            v = statistics.fmean(x[g] for x in groups) if groups else 0.0
            if v <= 0:
                continue
            ax.bar(i, v, bottom=bottom, color=group_colours[g], width=0.6, edgecolor="white", linewidth=2,
                   label=None if g in seen else g)
            seen.add(g)
            bottom += v
        total = statistics.fmean(r.get("total", 0.0) for r in rows) if rows else 0.0
        ax.text(i, bottom, f"{total:.1f} ms", ha="center", va="bottom", fontsize=9, color=vc.GT_COLOUR)
        ax2.plot([r.get("frame", k) for k, r in enumerate(rows)], [r.get("total", 0.0) for r in rows],
                 color=vc.colour(d), lw=1.5, label=labels[i])
    ax.set_xticks(range(len(runs)), labels, rotation=20, ha="right")
    ax.set_ylabel("mean ms per frame", color=vc.INK_SECONDARY)
    ax.set_title("Where the time goes (mean per stage)", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax2.set_yscale("log")
    ax2.set_xlabel("frame", color=vc.INK_SECONDARY)
    ax2.set_ylabel("total ms per frame (log)", color=vc.INK_SECONDARY)
    ax2.set_title("Per-frame latency", loc="left", fontsize=11)
    if len(runs) >= 2:
        ax2.legend(frameon=False, fontsize=9)
    for x in (ax, ax2):
        vc.style_axes(x)
    if a.title:
        fig.suptitle(a.title, x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

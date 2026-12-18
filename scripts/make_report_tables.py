"""Accuracy and speed tables (Markdown + CSV) from any set of vo_run output folders.

    python scripts/make_report_tables.py results/run_all_20261214_1200 --out-dir results/run_all_20261214_1200
    python scripts/make_report_tables.py results  (every run below results/)
Writes tables.md, accuracy.csv and speed.csv. Speedups are given against the single-threaded
own CPU baseline (cpu1) and the multi-threaded one (cpuN) of the same sequence, when present.
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vo_common as vc  # noqa: E402

SPEED_STAGES = ["features", "stereo_match", "temporal_match", "ransac_score", "pose", "total"]


def collect(roots):
    runs = []
    for r in roots:
        for d in vc.find_runs(r):
            s = vc.read_json(os.path.join(d, "summary.json"))
            m_path = os.path.join(d, "metrics.json")
            m = vc.read_json(m_path) if os.path.exists(m_path) else {}
            runs.append({"dir": d, "name": os.path.basename(d), "seq": s.get("sequence", "?"),
                         "backend": vc.backend_key(d), "summary": s, "metrics": m})
    return runs


def fmt(v, nd=2):
    return "-" if v is None else f"{v:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    runs = collect(a.roots)
    if not runs:
        sys.exit("no runs (summary.json) found")
    out = a.out_dir or a.roots[0]
    os.makedirs(out, exist_ok=True)

    md = ["# Results tables", ""]
    md += ["## Accuracy", "", "| Sequence | Run | Frames | t_err % | r_err deg/100 m | ATE m | Pose failures |",
           "|---|---|---:|---:|---:|---:|---:|"]
    acc_rows = []
    for r in runs:
        m, s = r["metrics"], r["summary"]
        row = [r["seq"], r["name"], s.get("frames"), m.get("t_err_pct"), m.get("r_err_deg_per_100m"),
               m.get("ate_rmse_m"), s.get("pose_failures")]
        acc_rows.append(row)
        md.append(f"| {row[0]} | {row[1]} | {row[2]} | {fmt(row[3])} | {fmt(row[4], 3)} | {fmt(row[5])} | {row[6]} |")

    md += ["", "## Speed (mean ms per frame; speedup vs own CPU 1 thread / N threads)", ""]
    md += ["| Sequence | Run | " + " | ".join(SPEED_STAGES) + " | FPS | x vs cpu1 | x vs cpuN |",
           "|---|---|" + "---:|" * (len(SPEED_STAGES) + 3)]
    speed_rows = []
    by_seq = {}
    for r in runs:
        by_seq.setdefault(r["seq"], {})[r["backend"]] = r
    for r in runs:
        st = r["summary"].get("stage_ms_mean", {})
        tot = r["summary"].get("total_ms_median_of_rep_means") or st.get("total")
        base1 = by_seq[r["seq"]].get("cpu1") or by_seq[r["seq"]].get("cpu")
        baseN = by_seq[r["seq"]].get("cpuN")
        def sp(b):
            if not b or not tot:
                return None
            bt = b["summary"].get("total_ms_median_of_rep_means")
            return bt / tot if bt else None
        vals = [st.get(k) for k in SPEED_STAGES[:-1]] + [tot]
        row = [r["seq"], r["name"]] + vals + [r["summary"].get("fps"), sp(base1), sp(baseN)]
        speed_rows.append(row)
        md.append(f"| {r['seq']} | {r['name']} | " + " | ".join(fmt(v) for v in vals) +
                  f" | {fmt(row[-3], 1)} | {fmt(row[-2], 1)} | {fmt(row[-1], 1)} |")

    env = runs[0]["summary"].get("env", {})
    md += ["", f"Hardware: {env.get('gpu', '?')} | CPU {env.get('cpu', '?')} | {env.get('compiler', '?')} | "
           f"build {env.get('build_type', '?')} | git {env.get('git_sha', '?')}", ""]

    with open(os.path.join(out, "tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    with open(os.path.join(out, "accuracy.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sequence", "run", "frames", "t_err_pct", "r_err_deg_per_100m", "ate_rmse_m", "pose_failures"])
        w.writerows(acc_rows)
    with open(os.path.join(out, "speed.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sequence", "run"] + [s + "_ms" for s in SPEED_STAGES] + ["fps", "speedup_vs_cpu1",
                                                                            "speedup_vs_cpuN"])
        w.writerows(speed_rows)
    print("\n".join(md))
    print("\nwrote", os.path.join(out, "tables.md"))


if __name__ == "__main__":
    main()

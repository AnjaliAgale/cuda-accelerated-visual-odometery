"""Collect a benchmark folder (scripts/bench.ps1) into report.md + stage_times.png.

    python scripts/make_report.py results/bench_<stamp>_<sha>
"""
import csv
import json
import os
import sys

STAGE_ORDER = ["features", "pyramid", "fast", "orb", "orb_opencv", "h2d", "d2h", "host_sort", "stereo_match",
               "triangulate", "temporal_match", "pose", "ransac", "ransac_p3p", "ransac_score", "refine", "total"]


def load(path):
    with open(path, encoding="utf-8-sig") as f:  # tolerate the BOM Windows PowerShell writes
        return json.load(f)


def telemetry_summary(path):
    if not os.path.exists(path):
        return None
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        r = csv.reader(f)
        header = [h.strip() for h in next(r)]
        for row in r:
            rows.append({h: v.strip() for h, v in zip(header, row)})

    def col(prefix):
        vals = []
        for row in rows:
            for k, v in row.items():
                if k.startswith(prefix):
                    try:
                        vals.append(float(v.split()[0]))
                    except (ValueError, IndexError):
                        pass
        return sorted(vals)

    def p(v, q):
        return v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))] if v else float("nan")

    sm, temp, pw = col("clocks.current.sm"), col("temperature.gpu"), col("power.draw")
    if not sm:
        sm = col("clocks.sm")
    reasons = set()
    for row in rows:
        for k, v in row.items():
            if k.startswith("clocks_event_reasons.active") and v not in ("0x0000000000000000", "0x0000000000000001"):
                reasons.add(v)
    return {"sm_clock_mhz_p50": p(sm, 0.5), "sm_clock_mhz_p05": p(sm, 0.05), "temp_c_p50": p(temp, 0.5),
            "temp_c_max": max(temp) if temp else float("nan"), "power_w_p50": p(pw, 0.5),
            "throttle_reason_codes": sorted(reasons), "samples": len(rows)}


def main():
    root = sys.argv[1]
    runs = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not os.path.isfile(os.path.join(d, "summary.json")):
            continue
        s = load(os.path.join(d, "summary.json"))
        m = load(os.path.join(d, "metrics.json")) if os.path.exists(os.path.join(d, "metrics.json")) else {}
        runs.append((name, s, m))
    env = load(os.path.join(root, "env.json")) if os.path.exists(os.path.join(root, "env.json")) else {}
    tel = telemetry_summary(os.path.join(root, "gpu_telemetry.csv"))

    lines = ["# Benchmark report", ""]
    if runs:
        e = runs[0][1].get("env", {})
        lines += ["## Environment", "",
                  f"- GPU: {e.get('gpu', '')}",
                  f"- CPU: {e.get('cpu', '')} ({env.get('cpu_threads_logical', '?')} logical threads)",
                  f"- OS: {env.get('os', '')}; power scheme: {env.get('power_scheme', '')}; AC: {env.get('ac_power', '')}",
                  f"- nvidia-smi: {env.get('nvidia_smi', '')}",
                  f"- OpenCV {e.get('opencv', '')}, {e.get('compiler', '')}, build {e.get('build_type', '')}, git {e.get('git_sha', '')}",
                  ""]
    if tel:
        lines += ["## GPU conditions during the run", "",
                  f"- SM clock p50 {tel['sm_clock_mhz_p50']:.0f} MHz (p05 {tel['sm_clock_mhz_p05']:.0f}), "
                  f"temperature p50 {tel['temp_c_p50']:.0f} C (max {tel['temp_c_max']:.0f}), power p50 {tel['power_w_p50']:.1f} W, "
                  f"{tel['samples']} samples",
                  f"- Active clock-event (throttle) reason codes seen: {', '.join(tel['throttle_reason_codes']) or 'none'}", ""]

    lines += ["## Accuracy and speed", "",
              "| run | frames | ms/frame | FPS | p95 ms | t_err % | r_err deg/100m | ATE m | pose failures |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, s, m in runs:
        lines.append(f"| {name} | {s['frames']} | {s['total_ms_median_of_rep_means']:.2f} | {s['fps']:.1f} | "
                     f"{s['total_ms_p95']:.2f} | {m.get('t_err_pct', float('nan')):.2f} | "
                     f"{m.get('r_err_deg_per_100m', float('nan')):.3f} | {m.get('ate_rmse_m', float('nan')):.2f} | "
                     f"{s['pose_failures']} |")
    lines.append("")

    stages = [st for st in STAGE_ORDER if any(st in s["stage_ms_mean"] for _, s, _ in runs)]
    lines += ["## Per-stage mean time (ms/frame, both images where applicable)", "",
              "| run | " + " | ".join(stages) + " |", "|---|" + "---:|" * len(stages)]
    for name, s, _ in runs:
        lines.append(f"| {name} | " + " | ".join(
            f"{s['stage_ms_mean'][st]:.3f}" if st in s["stage_ms_mean"] else "" for st in stages) + " |")
    lines.append("")

    # Speedups relative to single-threaded and multi-threaded CPU per sequence
    by_seq = {}
    for name, s, _ in runs:
        seq, cfg = name.split("_", 1)
        by_seq.setdefault(seq, {})[cfg] = s
    lines += ["## Speedup of CUDA over own CPU baseline", "",
              "| sequence | stage | cpu1 ms | cpuN ms | cuda ms | vs cpu1 | vs cpuN |", "|---|---|---:|---:|---:|---:|---:|"]
    for seq, cfgs in by_seq.items():
        if not all(k in cfgs for k in ("cpu1", "cpuN", "cuda")):
            continue
        for st in ("features", "stereo_match", "temporal_match", "ransac_score", "pose", "total"):
            a, b, g = (cfgs[k]["stage_ms_mean"].get(st) for k in ("cpu1", "cpuN", "cuda"))
            if a and b and g:
                lines.append(f"| {seq} | {st} | {a:.2f} | {b:.2f} | {g:.2f} | {a / g:.1f}x | {b / g:.1f}x |")
        if "cuda_mt" in cfgs:
            a, b, g = (cfgs[k]["stage_ms_mean"].get("total") for k in ("cpu1", "cpuN", "cuda_mt"))
            if a and b and g:
                lines.append(f"| {seq} | total (cuda_mt: GPU + {cfgs['cpuN']['pipeline'].split('cpuThreads=')[-1]} host threads) | "
                             f"{a:.2f} | {b:.2f} | {g:.2f} | {a / g:.1f}x | {b / g:.1f}x |")
    lines.append("")

    with open(os.path.join(root, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        main_stages = [st for st in ("features", "stereo_match", "triangulate", "temporal_match", "pose") if st in stages]
        fig, ax = plt.subplots(figsize=(10, 0.6 * len(runs) + 1.5))
        colors = ["#2a7de1", "#f08c00", "#7048e8", "#2b8a3e", "#c92a2a"]
        for i, (name, s, _) in enumerate(runs):
            left = 0.0
            for st, c in zip(main_stages, colors):
                v = s["stage_ms_mean"].get(st, 0.0)
                ax.barh(i, v, left=left, color=c, label=st if i == 0 else None)
                left += v
        ax.set_yticks(range(len(runs)))
        ax.set_yticklabels([r[0] for r in runs])
        ax.invert_yaxis()
        ax.set_xlabel("ms per frame")
        ax.legend(loc="lower right")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(root, "stage_times.png"), dpi=130)
    except Exception as ex:  # plotting is optional
        print("plot skipped:", ex)
    print("\n".join(lines))


if __name__ == "__main__":
    main()

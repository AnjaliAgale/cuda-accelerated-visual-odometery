"""Shared helpers for the Python scripts and the dashboard: .env loading, run discovery,
and the chart palette (validated categorical palette; colour follows the backend, never its rank).
"""
import csv
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Categorical slots (light surface). Fixed assignment per backend.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BACKEND_COLOUR = {
    "cuda": SERIES[0], "cpu1": SERIES[1], "cpu": SERIES[1], "cpuN": SERIES[2], "opencv": SERIES[3],
    "cuda_mt": SERIES[4], "cuda_features_only": SERIES[5],
}
GT_COLOUR = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

# Leaf stages folded into 8 display groups (one categorical slot each, fixed order; never cycled).
# "ransac" is the parent of ransac_p3p + ransac_score and is the only RANSAC entry for OpenCV.
STAGE_GROUPS = [
    ("Pyramid", ["pyramid"]),
    ("FAST + NMS", ["fast"]),
    ("ORB", ["orb", "orb_opencv"]),
    ("Transfers + sort", ["h2d", "d2h", "host_sort"]),
    ("Stereo match", ["stereo_match"]),
    ("Triangulate + refine", ["triangulate", "refine"]),
    ("Temporal match", ["temporal_match"]),
    ("RANSAC", ["ransac"]),
]


def group_ms(row):
    """{group name: ms} for one timings row (dict stage -> ms)."""
    return {g: sum(row.get(s, 0.0) for s in stages) for g, stages in STAGE_GROUPS}


def load_env(path=None):
    """Read KEY=VALUE lines from .env (falls back to .env.example) into os.environ (no overwrite)."""
    for name in ([path] if path else [os.path.join(REPO, ".env"), os.path.join(REPO, ".env.example")]):
        if name and os.path.exists(name):
            with open(name, encoding="utf-8-sig") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    v = v.strip().strip('"')
                    if v and (k.endswith("_DIR") or k.endswith("_ROOT")) and not os.path.isabs(v):
                        v = os.path.join(REPO, v)
                    os.environ.setdefault(k.strip(), v)
            break
    return os.environ


def read_json(path):
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def backend_key(run_dir):
    """Best-effort backend label of a run folder: suffix of 'seq90_cuda', or from summary.json."""
    name = os.path.basename(os.path.normpath(run_dir))
    for k in sorted(BACKEND_COLOUR, key=len, reverse=True):
        if name.endswith("_" + k) or name == k:
            return k
    s = os.path.join(run_dir, "summary.json")
    if os.path.exists(s):
        p = read_json(s).get("pipeline", "")
        if "features=cuda" in p:
            return "cuda"
        if "opencv" in p:
            return "opencv"
        if "cpuThreads=1" in p:
            return "cpu1"
        return "cpuN"
    return name


def colour(run_dir):
    return BACKEND_COLOUR.get(backend_key(run_dir), SERIES[6])


def load_traj(path):
    """KITTI-format poses -> list of (x, y, z)."""
    pts = []
    with open(path) as f:
        for line in f:
            v = line.split()
            if len(v) == 12:
                pts.append((float(v[3]), float(v[7]), float(v[11])))
    return pts


def load_timings(path):
    """timings.csv -> (stage names, list of dict rows)."""
    with open(path, encoding="utf-8-sig") as f:
        r = csv.DictReader(f)
        rows = [{k: float(v) for k, v in row.items()} for row in r]
    return (list(rows[0].keys()) if rows else []), rows


def find_runs(root):
    """All folders below root that contain a summary.json (one vo_run output each)."""
    out = []
    for d, _dirs, files in os.walk(root):
        if "summary.json" in files:
            out.append(d)
    return sorted(out)


def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

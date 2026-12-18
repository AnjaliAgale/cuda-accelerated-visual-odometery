"""KITTI odometry evaluation (port of the official devkit logic) + ATE + plots.

    python scripts/eval_kitti.py --gt results/x/traj_gt.txt --est results/x/traj_est.txt --out results/x

Metrics
  t_err  : average translational error [%] over all sub-trajectories of length L in `lengths`
           (KITTI: 100..800 m, first frames every 10 frames) -- same as the KITTI leaderboard
  r_err  : average rotational error [deg/100 m] over the same sub-trajectories
  ate    : absolute trajectory error RMSE [m] after SE(3) alignment (no scale: stereo is metric)
  rpe    : relative pose error RMSE of 1-frame motion [m] and [deg]
For sequences shorter than 800 m the KITTI lengths that fit are used; if none fit, the
lengths are scaled to 10%..80% of the path length (reported in metrics.json).
"""
import argparse
import json
import os

import numpy as np

KITTI_LENGTHS = [100, 200, 300, 400, 500, 600, 700, 800]
STEP = 10


def load_poses(path):
    data = np.loadtxt(path, ndmin=2)
    T = np.tile(np.eye(4), (len(data), 1, 1))
    T[:, :3, :] = data.reshape(-1, 3, 4)
    return T


def trajectory_distances(T):
    d = np.zeros(len(T))
    d[1:] = np.cumsum(np.linalg.norm(np.diff(T[:, :3, 3], axis=0), axis=1))
    return d


def rot_angle(R):
    return np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))


def last_frame_from_segment(dist, first, length):
    idx = np.nonzero(dist > dist[first] + length)[0]
    return int(idx[0]) if len(idx) else -1


def kitti_errors(gt, est, lengths):
    dist = trajectory_distances(gt)
    errs = []  # (first, r_err [rad/m], t_err [ratio], length)
    for first in range(0, len(gt), STEP):
        for L in lengths:
            last = last_frame_from_segment(dist, first, L)
            if last < 0:
                continue
            dg = np.linalg.inv(gt[first]) @ gt[last]
            de = np.linalg.inv(est[first]) @ est[last]
            E = np.linalg.inv(de) @ dg
            errs.append((first, rot_angle(E[:3, :3]) / L, np.linalg.norm(E[:3, 3]) / L, L))
    return errs


def umeyama_se3(src, dst):
    """R, t minimising ||dst - (R src + t)|| (no scale)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    C = (dst - mu_d).T @ (src - mu_s) / len(src)
    U, _, Vt = np.linalg.svd(C)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    return R, mu_d - R @ mu_s


def evaluate(gt, est):
    n = min(len(gt), len(est))
    gt, est = gt[:n], est[:n]
    total = trajectory_distances(gt)[-1]
    lengths = [L for L in KITTI_LENGTHS if L < total]
    scaled = False
    if not lengths:
        lengths = [total * f for f in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)]
        scaled = True
    errs = kitti_errors(gt, est, lengths)
    t_err = 100.0 * np.mean([e[2] for e in errs]) if errs else float("nan")
    r_err = np.degrees(np.mean([e[1] for e in errs])) * 100.0 if errs else float("nan")

    R, t = umeyama_se3(est[:, :3, 3], gt[:, :3, 3])
    aligned = est[:, :3, 3] @ R.T + t
    ate = float(np.sqrt(np.mean(np.sum((aligned - gt[:, :3, 3]) ** 2, axis=1))))

    rpe_t, rpe_r = [], []
    for i in range(n - 1):
        E = np.linalg.inv(np.linalg.inv(est[i]) @ est[i + 1]) @ (np.linalg.inv(gt[i]) @ gt[i + 1])
        rpe_t.append(np.linalg.norm(E[:3, 3]))
        rpe_r.append(np.degrees(rot_angle(E[:3, :3])))
    final_err = float(np.linalg.norm(est[-1, :3, 3] - gt[-1, :3, 3]))
    return {
        "frames": n,
        "path_length_m": float(total),
        "lengths_m": [float(L) for L in lengths],
        "lengths_scaled": scaled,
        "segments": len(errs),
        "t_err_pct": float(t_err),
        "r_err_deg_per_100m": float(r_err),
        "ate_rmse_m": ate,
        "rpe_trans_rmse_m": float(np.sqrt(np.mean(np.square(rpe_t)))) if rpe_t else float("nan"),
        "rpe_rot_rmse_deg": float(np.sqrt(np.mean(np.square(rpe_r)))) if rpe_r else float("nan"),
        "final_position_error_m": final_err,
    }, gt, est


def plot(gt, est, out_dir, title, label="estimate"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    ax[0].plot(gt[:, 0, 3], gt[:, 2, 3], color="#222222", lw=2, label="ground truth")
    ax[0].plot(est[:, 0, 3], est[:, 2, 3], color="#2a7de1", lw=1.5, label=label)
    ax[0].plot(gt[0, 0, 3], gt[0, 2, 3], "o", color="#222222")
    ax[0].set_aspect("equal", adjustable="datalim")
    ax[0].set_xlabel("x [m]")
    ax[0].set_ylabel("z [m]")
    ax[0].set_title(f"{title}: top view")
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    err = np.linalg.norm(est[:, :3, 3] - gt[:, :3, 3], axis=1)
    ax[1].plot(trajectory_distances(gt), err, color="#d9480f")
    ax[1].set_xlabel("distance travelled [m]")
    ax[1].set_ylabel("position error [m]")
    ax[1].set_title("position error (no alignment)")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, "trajectory.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--est", required=True)
    ap.add_argument("--out", default=None, help="folder for metrics.json and trajectory.png")
    ap.add_argument("--title", default="")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()
    m, gt, est = evaluate(load_poses(a.gt), load_poses(a.est))
    out = a.out or os.path.dirname(os.path.abspath(a.est))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(m, f, indent=2)
    if not a.no_plot:
        m["plot"] = plot(gt, est, out, a.title or os.path.basename(out))
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()

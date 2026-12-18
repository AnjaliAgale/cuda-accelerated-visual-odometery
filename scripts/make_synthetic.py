"""Generate a synthetic rectified stereo sequence in KITTI odometry format.

Ray-traces a textured "street" (ground plane + two building facades + sky) seen by a stereo
camera with KITTI's grey-camera calibration (fx = 718.856, baseline 0.537 m, 1241x376).
The camera drives forward at ~1 m/frame along a gently curving path, so ground-truth poses are
exact. Useful as a fallback while KITTI access is pending, and for regression tests.

    python scripts/make_synthetic.py --out D:/data/synthetic/dataset --seq 90 --frames 300

Output:  <out>/sequences/<seq>/{image_0,image_1}/%06d.png, calib.txt, times.txt
         <out>/poses/<seq>.txt
"""
import argparse
import os
import time

import numpy as np
from PIL import Image

FX = FY = 718.856
CX, CY = 607.1928, 185.2157
BASELINE = 0.537165
W, H = 1241, 376

GROUND_Y = 1.65      # ground is 1.65 m below the camera (KITTI: y axis points down)
WALL_X = 9.0         # building facades at x = +-9 m
WALL_TOP = -8.0      # facades are ~9.6 m tall
SKY = 0.80


def hash2(i, j, seed):
    """Integer hash of two int arrays -> [0, 1)."""
    h = (i.astype(np.int64) * 73856093) ^ (j.astype(np.int64) * 19349663) ^ (seed * 83492791)
    h = (h ^ (h >> 13)) * 1274126177
    h = h ^ (h >> 16)
    return (h & 0xFFFF).astype(np.float64) / 65536.0


def texture(a, b, seed):
    """Multi-scale blocky texture: piecewise-constant cells give strong, well-localised corners."""
    t = 0.55 * hash2(np.floor(a / 0.9), np.floor(b / 0.9), seed)
    t += 0.30 * hash2(np.floor(a / 0.3), np.floor(b / 0.3), seed + 1)
    t += 0.15 * hash2(np.floor(a / 0.11), np.floor(b / 0.11), seed + 2)
    return t


def render(R, c, ss=2, rng=None):
    """Render one camera (rotation R camera->world, centre c) with ss x ss supersampling."""
    acc = np.zeros((H, W))
    offs = (np.arange(ss) + 0.5) / ss - 0.5
    us, vs = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    for oy in offs:
        for ox in offs:
            dc = np.stack([(us + ox - CX) / FX, (vs + oy - CY) / FY, np.ones_like(us)], axis=-1)
            d = dc @ R.T  # world directions
            dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
            img = np.full((H, W), SKY)
            tbest = np.full((H, W), np.inf)
            with np.errstate(divide="ignore", invalid="ignore"):
                # ground plane y = GROUND_Y
                t = (GROUND_Y - c[1]) / dy
                hit = (dy > 1e-9) & (t > 0)
                x, z = c[0] + t * dx, c[2] + t * dz
                val = texture(x, z, 1)
                upd = hit & (t < tbest)
                img[upd], tbest[upd] = val[upd], t[upd]
                # facades x = +-WALL_X
                for side, seed in ((WALL_X, 7), (-WALL_X, 13)):
                    t = (side - c[0]) / dx
                    y, z = c[1] + t * dy, c[2] + t * dz
                    hit = (t > 0) & (y < GROUND_Y) & (y > WALL_TOP)
                    val = texture(z, y, seed)
                    upd = hit & (t < tbest)
                    img[upd], tbest[upd] = val[upd], t[upd]
            # distance fade towards mid-grey (atmospheric perspective; also limits aliasing)
            fade = np.clip((tbest - 60.0) / 120.0, 0.0, 1.0)
            fade[~np.isfinite(tbest)] = 0.0
            acc += img * (1 - fade) + 0.5 * fade
    img = acc / (ss * ss)
    img = img * 220 + 15
    if rng is not None:
        img += rng.normal(0, 1.5, img.shape)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def trajectory(n):
    """Camera-to-world poses: forward ~1 m/frame, gentle S-curve yaw, small bob and pitch."""
    poses = []
    p = np.zeros(3)
    for k in range(n):
        yaw = 0.12 * np.sin(2 * np.pi * k / 200.0)
        pitch = 0.01 * np.sin(2 * np.pi * k / 37.0)
        cy_, sy_ = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)
        Ry = np.array([[cy_, 0, sy_], [0, 1, 0], [-sy_, 0, cy_]])
        Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        R = Ry @ Rx
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = p + np.array([0.0, 0.05 * np.sin(2 * np.pi * k / 23.0), 0.0])
        poses.append(T)
        speed = 1.0 + 0.2 * np.sin(2 * np.pi * k / 90.0)
        p = p + speed * (Ry @ np.array([0.0, 0.0, 1.0]))
    # Express relative to the first camera (KITTI convention: pose 0 = identity)
    T0inv = np.linalg.inv(poses[0])
    return [T0inv @ T for T in poses]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.environ.get("VO_SYNTH_ROOT", "D:/data/synthetic/dataset"))
    ap.add_argument("--seq", type=int, default=90)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--ss", type=int, default=2, help="supersampling factor per axis")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    seq = f"{a.seq:02d}"
    sdir = os.path.join(a.out, "sequences", seq)
    os.makedirs(os.path.join(sdir, "image_0"), exist_ok=True)
    os.makedirs(os.path.join(sdir, "image_1"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "poses"), exist_ok=True)

    P0 = f"{FX:.12e} 0 {CX:.12e} 0 0 {FY:.12e} {CY:.12e} 0 0 0 1 0"
    P1 = f"{FX:.12e} 0 {CX:.12e} {-FX * BASELINE:.12e} 0 {FY:.12e} {CY:.12e} 0 0 0 1 0"
    with open(os.path.join(sdir, "calib.txt"), "w") as f:
        f.write(f"P0: {P0}\nP1: {P1}\n")
    with open(os.path.join(sdir, "times.txt"), "w") as f:
        for k in range(a.frames):
            f.write(f"{0.1 * k:.6e}\n")

    poses = trajectory(a.frames)
    with open(os.path.join(a.out, "poses", f"{seq}.txt"), "w") as f:
        for T in poses:
            f.write(" ".join(f"{v:.9e}" for v in T[:3, :].reshape(-1)) + "\n")

    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    for k, T in enumerate(poses):
        R, c = T[:3, :3], T[:3, 3]
        cR = c + R @ np.array([BASELINE, 0.0, 0.0])  # right camera is +x in the camera frame
        Image.fromarray(render(R, c, a.ss, rng)).save(os.path.join(sdir, "image_0", f"{k:06d}.png"))
        Image.fromarray(render(R, cR, a.ss, rng)).save(os.path.join(sdir, "image_1", f"{k:06d}.png"))
        if k % 25 == 0 or k + 1 == a.frames:
            print(f"frame {k + 1}/{a.frames}  ({time.time() - t0:.0f} s)", flush=True)
    length = sum(np.linalg.norm(poses[i + 1][:3, 3] - poses[i][:3, 3]) for i in range(len(poses) - 1))
    print(f"done: {a.frames} frames, path length {length:.1f} m -> {a.out}")


if __name__ == "__main__":
    main()

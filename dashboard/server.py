"""cuda-vo dashboard server (Python standard library only).

    .venv\\Scripts\\python dashboard\\server.py            # http://127.0.0.1:8765 (from .env)
    .venv\\Scripts\\python dashboard\\server.py --port 9000 --no-browser

Serves dashboard/static and a small JSON API over the repository's results/ folder:
  GET  /api/system              GPU (nvidia-smi), build, git, dataset availability
  GET  /api/telemetry           one nvidia-smi sample (clocks, temperature, power, utilisation)
  GET  /api/datasets            sequences found under the .env dataset roots
  GET  /api/runs                every vo_run output folder below results/ (summary + metrics)
  GET  /api/run?id=<rel path>   one run: trajectory, ground truth, timings, per-frame stats
  GET  /api/gt?dataset=&seq=&frames=   ground-truth top view of a KITTI-format sequence
  GET  /api/file?path=<rel>     an image/CSV/MD file below results/ (path-checked)
  POST /api/jobs                start vo_run {dataset, seq, backend, threads, frames}
  GET  /api/jobs/<id>?since=N   live progress: trajectory points from index N, log tail, state
  POST /api/viz                 run viz_features {dataset, seq, frame, backend} -> PNG path
  GET  /api/cameras             cameras Windows reports, e.g. laptop webcam and a Phone Link phone
  POST /api/live/start          start live_demo {source: laptop | phone | camera | url | file, camera, url, file,
                                backend, fov, realtime, window} -> job (poll with GET /api/jobs/<id>)
  POST /api/live/stop           {id}: stop it cleanly; the path is saved to results/live/<run>/
Only listens on localhost by default; it launches local executables with validated arguments.
"""
import argparse
import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
import vo_common as vc  # noqa: E402

vc.load_env()
RESULTS = os.path.join(REPO, "results")
STATIC = os.path.join(HERE, "static")
PRESET = os.environ.get("VO_PRESET", "win-release")
BIN = os.path.join(REPO, "build", PRESET)
PY = os.path.join(REPO, ".venv", "Scripts", "python.exe")
if not os.path.exists(PY):
    PY = sys.executable

BACKENDS = {"cpu", "cuda", "opencv"}
DATASETS = {"synthetic", "kitti", "euroc"}
JOBS = {}
JOBS_LOCK = threading.Lock()
MAX_POINTS = 2500


def dataset_root(ds):
    return {"synthetic": os.environ.get("VO_SYNTH_ROOT", ""), "kitti": os.environ.get("VO_KITTI_ROOT", ""),
            "euroc": os.environ.get("VO_EUROC_ROOT", "")}[ds]


def list_sequences(ds):
    root = dataset_root(ds)
    if not root or not os.path.isdir(root):
        return []
    if ds == "euroc":
        return [0] if os.path.isdir(os.path.join(root, "mav0")) else []
    sdir = os.path.join(root, "sequences")
    if not os.path.isdir(sdir):
        return []
    out = []
    for n in sorted(os.listdir(sdir)):
        if n.isdigit() and os.path.exists(os.path.join(sdir, n, "calib.txt")):
            frames = len(os.listdir(os.path.join(sdir, n, "image_0"))) if os.path.isdir(
                os.path.join(sdir, n, "image_0")) else 0
            out.append({"seq": int(n), "frames": frames,
                        "ground_truth": os.path.exists(os.path.join(root, "poses", n + ".txt"))})
    return out


def nvidia_smi(fields):
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5)
        vals = [v.strip() for v in r.stdout.strip().splitlines()[0].split(",")]
        return dict(zip(fields, vals))
    except Exception:  # noqa: BLE001 - no GPU / no driver
        return None


def git_sha():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True,
                              timeout=5).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def downsample(pts, n=MAX_POINTS):
    if len(pts) <= n:
        return pts
    step = len(pts) / n
    return [pts[int(i * step)] for i in range(n)] + [pts[-1]]


def safe_results_path(rel):
    p = os.path.realpath(os.path.join(RESULTS, rel))
    if not p.startswith(os.path.realpath(RESULTS) + os.sep):
        raise ValueError("path outside results/")
    return p


def run_info(d):
    s = vc.read_json(os.path.join(d, "summary.json"))
    m_path = os.path.join(d, "metrics.json")
    m = vc.read_json(m_path) if os.path.exists(m_path) else {}
    rel = os.path.relpath(d, RESULTS).replace("\\", "/")
    return {"id": rel, "name": os.path.basename(d), "group": os.path.dirname(rel), "backend": vc.backend_key(d),
            "sequence": s.get("sequence"), "frames": s.get("frames"), "pipeline": s.get("pipeline"),
            "ms": s.get("total_ms_median_of_rep_means"), "fps": s.get("fps"), "failures": s.get("pose_failures"),
            "stages": s.get("stage_ms_mean", {}),
            "groups": vc.group_ms(s.get("stage_ms_mean", {})), "t_err": m.get("t_err_pct"), "r_err": m.get("r_err_deg_per_100m"),
            "ate": m.get("ate_rmse_m"), "mtime": os.path.getmtime(os.path.join(d, "summary.json")),
            "images": [f for f in ("trajectory.png",) if os.path.exists(os.path.join(d, f))]}


def run_detail(rel):
    d = safe_results_path(rel)
    info = run_info(d)
    est = vc.load_traj(os.path.join(d, "traj_est.txt"))
    gt_path = os.path.join(d, "traj_gt.txt")
    gt = vc.load_traj(gt_path) if os.path.exists(gt_path) else []
    names, rows = vc.load_timings(os.path.join(d, "timings.csv")) if os.path.exists(
        os.path.join(d, "timings.csv")) else ([], [])
    inliers = []
    st = os.path.join(d, "stats.csv")
    if os.path.exists(st):
        import csv
        with open(st, encoding="utf-8-sig") as f:
            inliers = [int(float(r["inliers"])) for r in csv.DictReader(f)]
    info.update({"est": downsample([[p[0], p[2]] for p in est]), "gt": downsample([[p[0], p[2]] for p in gt]),
                 "frame_ms": downsample([r.get("total", 0.0) for r in rows]),
                 "stage_names": [n for n in names if n not in ("frame",)], "inliers": downsample(inliers)})
    return info


def ground_truth(ds, seq, frames=0):
    """x-z ground truth relative to frame 0 (T0^-1 * Ti), like vo_run's traj_gt.txt."""
    if ds not in ("synthetic", "kitti"):
        return []
    path = os.path.join(dataset_root(ds), "poses", f"{seq:02d}.txt")
    if not os.path.exists(path):
        return []
    poses = []
    with open(path) as f:
        for line in f:
            v = [float(x) for x in line.split()]
            if len(v) == 12:
                poses.append(v)
            if frames and len(poses) >= frames:
                break
    if not poses:
        return []
    p0 = poses[0]
    R0 = [[p0[0], p0[1], p0[2]], [p0[4], p0[5], p0[6]], [p0[8], p0[9], p0[10]]]
    t0 = [p0[3], p0[7], p0[11]]
    out = []
    for p in poses:
        d = [p[3] - t0[0], p[7] - t0[1], p[11] - t0[2]]
        # R0^T * (t_i - t_0): x and z components
        out.append([R0[0][0] * d[0] + R0[1][0] * d[1] + R0[2][0] * d[2],
                    R0[0][2] * d[0] + R0[1][2] * d[1] + R0[2][2] * d[2]])
    return downsample(out)


# ------------------------------------------------------------------ jobs
class Job:
    def __init__(self, kind, args, out_rel):  # noqa: D107
        self.id = uuid.uuid4().hex[:10]
        self.kind, self.args, self.out_rel = kind, args, out_rel
        self.state, self.points, self.ms, self.log = "starting", [], [], []
        self.done, self.total, self.started, self.error = 0, 0, time.time(), None

        self.proc, self.extra = None, {}

    def to_json(self, since=0):
        return {"id": self.id, "kind": self.kind, "state": self.state, "done": self.done, "total": self.total,
                "points": self.points[since:], "ms": self.ms[since:], "next": len(self.points),
                "log": self.log[-12:], "run": self.out_rel, "error": self.error,
                "elapsed": round(time.time() - self.started, 1), **self.extra}


def run_vo_job(job, eval_after):
    try:
        job.state = "running"
        p = subprocess.Popen(job.args, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             bufsize=1, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for line in p.stdout:
            line = line.rstrip()
            if line.startswith("@progress"):
                v = line.split()
                # @progress rep frame frames ms x y z inliers
                if v[1] == "0":
                    job.done, job.total = int(v[2]), int(v[3])
                    job.points.append([float(v[5]), float(v[7])])
                    job.ms.append(float(v[4]))
            elif line:
                job.log.append(line)
        rc = p.wait()
        if rc != 0:
            job.state, job.error = "failed", f"vo_run exited with {rc}"
            return
        out = safe_results_path(job.out_rel)
        if eval_after and os.path.exists(os.path.join(out, "traj_gt.txt")):
            job.state = "evaluating"
            r = subprocess.run([PY, os.path.join(REPO, "scripts", "eval_kitti.py"), "--gt",
                                os.path.join(out, "traj_gt.txt"), "--est", os.path.join(out, "traj_est.txt"),
                                "--out", out, "--title", os.path.basename(out)], capture_output=True, text=True)
            job.log += [l for l in r.stdout.splitlines() if l.strip()][-4:]
        job.state = "done"
    except Exception as e:  # noqa: BLE001
        job.state, job.error = "failed", str(e)


def start_run(body):
    ds = body.get("dataset", "synthetic")
    backend = body.get("backend", "cuda")
    if ds not in DATASETS or backend not in BACKENDS:
        raise ValueError("bad dataset/backend")
    seq = int(body.get("seq", 90))
    threads = max(1, min(64, int(body.get("threads", 1))))
    frames = max(0, int(body.get("frames", 0)))
    exe = os.path.join(BIN, "vo_run.exe")
    if not os.path.exists(exe):
        raise ValueError(f"{exe} not built yet: run .\\run.ps1")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    tag = f"{backend}{threads if backend == 'cpu' else ''}"
    out_rel = f"dashboard/{stamp}_{ds}{seq:02d}_{tag}"
    args = [exe, "--dataset", ds, "--root", dataset_root(ds), "--seq", str(seq), "--backend", backend,
            "--threads", str(threads), "--warmup", "5", "--progress", "1", "--out", safe_results_path(out_rel)]
    if ds == "euroc" and backend == "cuda":
        args += ["--rectify", "cuda"]
    if frames:
        args += ["--frames", str(frames)]
    job = Job("vo_run", args, out_rel)
    with JOBS_LOCK:
        JOBS[job.id] = job
    threading.Thread(target=run_vo_job, args=(job, True), daemon=True).start()
    return job


# ------------------------------------------------------------------ live camera (live_demo.exe)
LIVE_BACKENDS = {"cuda", "cpu", "cpu1"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm", ".wmv"}


def run_live_job(job):
    """Reads live_demo's '@live' lines: one per camera frame, with the current camera position."""
    try:
        job.state = "running"
        for line in job.proc.stdout:
            line = line.rstrip()
            if line.startswith("@live"):
                # @live frame time_s ms x y z keyframes features matches inliers backend status...
                v = line.split(maxsplit=12)
                frame, t, ms = int(v[1]), float(v[2]), float(v[3])
                x, z, kf = float(v[4]), float(v[6]), int(v[7])
                job.done = frame
                job.ms.append(ms)
                # a new path point only when a new keyframe pose was added
                if kf != job.extra.get("keyframes"):
                    job.points.append([x, z])
                job.extra.update({"keyframes": kf, "time_s": t, "features": int(v[8]), "matches": int(v[9]),
                                  "inliers": int(v[10]), "backend": v[11], "status": v[12] if len(v) > 12 else ""})
            elif line.startswith("@path"):
                # loop closure (or reset) corrected earlier points: replace the whole path
                v = [float(x) for x in line.split()[1:]]
                job.points[:] = [[v[i], v[i + 1]] for i in range(0, len(v) - 1, 2)]
                job.extra["path_version"] = job.extra.get("path_version", 0) + 1
                if len(job.points) <= 1:
                    job.extra["loops"] = []
            elif line.startswith("@loop"):
                _, i0, i1 = line.split()
                job.extra.setdefault("loops", []).append([int(i0), int(i1)])
            elif line:
                job.log.append(line)
        rc = job.proc.wait()
        if rc != 0 and job.state != "stopping":
            job.state, job.error = "failed", f"live_demo exited with {rc}"
            return
        job.state = "done"
    except Exception as e:  # noqa: BLE001
        job.state, job.error = "failed", str(e)


def start_live(body):
    with JOBS_LOCK:
        if any(j.kind == "live" and j.state in ("starting", "running", "stopping") for j in JOBS.values()):
            raise ValueError("a live session is already running: stop it first")
    exe = os.path.join(BIN, "live_demo.exe")
    if not os.path.exists(exe):
        raise ValueError(f"{exe} not built yet: run .\\scripts\\build.ps1")
    source = body.get("source", "camera")
    backend = body.get("backend", "cuda")
    if backend not in LIVE_BACKENDS:
        raise ValueError("bad backend")
    fov = float(body.get("fov", 70))
    if not 20 <= fov <= 170:
        raise ValueError("FOV must be between 20 and 170 degrees")
    args = [exe]
    if source in ("laptop", "phone"):  # picked by name from Windows' camera list
        args.append("--" + source)
        tag = source
    elif source == "camera":
        cam = int(body.get("camera", 0))
        if not 0 <= cam <= 9:
            raise ValueError("camera index must be 0-9")
        args += ["--camera", str(cam)]
        tag = f"camera{cam}"
    elif source == "url":
        url = str(body.get("url", "")).strip()
        if not re.fullmatch(r"(https?|rtsp)://[^\s\"']+", url):
            raise ValueError("stream URL must start with http://, https:// or rtsp://")
        args += ["--video", url]
        tag = "stream"
    elif source == "file":
        path = str(body.get("file", "")).strip().strip('"')
        if not os.path.isfile(path) or os.path.splitext(path)[1].lower() not in VIDEO_EXT:
            raise ValueError("video file not found (or not a video): " + path)
        args += ["--video", path]
        if body.get("realtime", True):
            args.append("--realtime")
        tag = "video"
    else:
        raise ValueError("bad source")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_rel = f"live/{stamp}_{tag}_{backend}"
    out = safe_results_path(out_rel)
    os.makedirs(out, exist_ok=True)
    stop_file = os.path.join(out, "STOP")
    args += ["--backend", backend, "--fov", f"{fov:g}", "--progress", "--out", out,
             "--preview", os.path.join(out, "preview.jpg"), "--stop-file", stop_file]
    if not body.get("window", False):
        args.append("--headless")
    job = Job("live", args, out_rel)
    job.extra = {"stop_file": stop_file, "preview": out_rel + "/preview.jpg", "source": source}
    job.proc = subprocess.Popen(args, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                bufsize=1, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    with JOBS_LOCK:
        JOBS[job.id] = job
    threading.Thread(target=run_live_job, args=(job,), daemon=True).start()
    return job


def list_cameras():
    """Cameras as Windows lists them (Media Foundation order), classified laptop / phone / ir / other."""
    exe = os.path.join(BIN, "live_demo.exe")
    if not os.path.exists(exe):
        return []
    r = subprocess.run([exe, "--list-cameras"], capture_output=True, text=True, timeout=20,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    cams = []
    for line in r.stdout.splitlines():
        if line.startswith("@camera"):
            _, idx, kind, name = line.split(" ", 3)
            cams.append({"index": int(idx), "kind": kind, "name": name})
    return cams


def stop_live(body):
    job = JOBS.get(str(body.get("id", "")))
    if not job or job.kind != "live":
        raise ValueError("no such live session")
    if job.state in ("running", "starting"):
        job.state = "stopping"
        with open(job.extra["stop_file"], "w") as f:  # live_demo saves its path and exits
            f.write("stop")

        def force_kill():  # a blocked camera read could keep it alive: give it 8 s
            time.sleep(8)
            if job.proc and job.proc.poll() is None:
                job.proc.kill()
        threading.Thread(target=force_kill, daemon=True).start()
    return job


def stop_all_live(timeout=8.0):
    """On dashboard shutdown: stop every live camera session (saving its path), so none is
    left running headless with the camera open."""
    live = [j for j in list(JOBS.values()) if j.kind == "live" and j.proc and j.proc.poll() is None]
    for j in live:
        try:
            with open(j.extra["stop_file"], "w") as f:
                f.write("stop")
        except OSError:
            pass
    end = time.time() + timeout
    for j in live:
        try:
            j.proc.wait(max(0.1, end - time.time()))
        except subprocess.TimeoutExpired:
            j.proc.kill()
    if live:
        print(f"stopped {len(live)} live camera session(s); paths saved under results/live/", flush=True)


def run_viz(body):
    ds = body.get("dataset", "synthetic")
    backend = body.get("backend", "cuda")
    if ds not in DATASETS or backend not in BACKENDS:
        raise ValueError("bad dataset/backend")
    seq, frame = int(body.get("seq", 90)), max(1, int(body.get("frame", 1)))
    exe = os.path.join(BIN, "viz_features.exe")
    if not os.path.exists(exe):
        raise ValueError("viz_features.exe not built yet: run .\\run.ps1")
    rel = f"_viz/{ds}{seq:02d}_{frame:06d}_{backend}.png"
    out = safe_results_path(rel)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    js = out[:-4] + ".json"
    r = subprocess.run([exe, "--dataset", ds, "--root", dataset_root(ds), "--seq", str(seq), "--frame", str(frame),
                        "--backend", backend, "--out", out, "--json", js], capture_output=True, text=True, timeout=120,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode != 0:
        raise ValueError((r.stderr or r.stdout).strip()[-400:])
    return {"image": rel, "info": vc.read_json(js), "t": time.time()}


# ------------------------------------------------------------------ HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "cuda-vo-dashboard"

    def log_message(self, fmt, *args):  # quiet
        pass

    def send_json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def send_file(self, path):
        if not os.path.isfile(path):
            return self.send_json({"error": "not found"}, 404)
        ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
        with open(path, "rb") as f:
            b = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def body(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def do_GET(self):  # noqa: N802
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/api/system":
                gpu = nvidia_smi(["name", "driver_version", "memory.total", "clocks.max.sm", "power.limit"])
                return self.send_json({
                    "gpu": gpu, "git": git_sha(), "preset": PRESET,
                    "built": {n: os.path.exists(os.path.join(BIN, n + ".exe"))
                              for n in ("vo_run", "viz_features", "bench_stage", "hello_cuda", "vo_unit_tests",
                                        "live_demo")},
                    "datasets": {d: {"root": dataset_root(d), "sequences": list_sequences(d)} for d in DATASETS},
                    "cpu_threads": os.cpu_count(), "stage_groups": [g for g, _ in vc.STAGE_GROUPS]})
            if u.path == "/api/telemetry":
                return self.send_json(nvidia_smi(["temperature.gpu", "clocks.sm", "clocks.mem", "power.draw",
                                                  "utilization.gpu", "memory.used", "pstate"]) or {})
            if u.path == "/api/cameras":
                return self.send_json(list_cameras())
            if u.path == "/api/datasets":
                return self.send_json({d: list_sequences(d) for d in DATASETS})
            if u.path == "/api/runs":
                runs = [run_info(d) for d in vc.find_runs(RESULTS)] if os.path.isdir(RESULTS) else []
                runs.sort(key=lambda r: r["mtime"], reverse=True)
                return self.send_json(runs)
            if u.path == "/api/run":
                return self.send_json(run_detail(q["id"]))
            if u.path == "/api/gt":
                return self.send_json(ground_truth(q.get("dataset", "synthetic"), int(q.get("seq", 90)),
                                                   int(q.get("frames", 0))))
            if u.path == "/api/file":
                return self.send_file(safe_results_path(q["path"]))
            m = re.fullmatch(r"/api/jobs/([0-9a-f]+)", u.path)
            if m:
                job = JOBS.get(m.group(1))
                return self.send_json(job.to_json(int(q.get("since", 0))) if job else {"error": "no job"},
                                      200 if job else 404)
            if u.path == "/api/jobs":
                return self.send_json([j.to_json(len(j.points)) for j in JOBS.values()])
            rel = "index.html" if u.path in ("/", "") else u.path.lstrip("/")
            p = os.path.realpath(os.path.join(STATIC, rel))
            if not p.startswith(os.path.realpath(STATIC)):
                return self.send_json({"error": "forbidden"}, 403)
            return self.send_file(p)
        except (ValueError, KeyError, FileNotFoundError) as e:
            return self.send_json({"error": str(e)}, 400)

    def do_POST(self):  # noqa: N802
        u = urlparse(self.path)
        try:
            if u.path == "/api/jobs":
                return self.send_json(start_run(self.body()).to_json())
            if u.path == "/api/viz":
                return self.send_json(run_viz(self.body()))
            if u.path == "/api/live/start":
                return self.send_json(start_live(self.body()).to_json())
            if u.path == "/api/live/stop":
                return self.send_json(stop_live(self.body()).to_json())
            return self.send_json({"error": "not found"}, 404)
        except (ValueError, KeyError, subprocess.TimeoutExpired) as e:
            return self.send_json({"error": str(e)}, 400)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("VO_DASHBOARD_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("VO_DASHBOARD_PORT", "8765")))
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--tab", default="", choices=["", "overview", "live", "camera", "runs", "features"],
                    help="tab to open in the browser, e.g. camera")
    a = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    url = f"http://{a.host}:{a.port}/"
    print(f"cuda-vo dashboard: {url}  (Ctrl+C to stop)", flush=True)
    if not a.no_browser:
        open_url = url + ("#" + a.tab if a.tab else "")
        threading.Timer(0.8, lambda: webbrowser.open(open_url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_all_live()


if __name__ == "__main__":
    main()

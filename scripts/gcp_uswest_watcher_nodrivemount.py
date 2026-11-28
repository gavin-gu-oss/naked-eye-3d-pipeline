#!/usr/bin/env python3
"""
GCP US-West (uswest1-v6) Zero-Touch Watcher v3 (NO colab drivemount, ZERO manual OAuth popups!)
"""
import os, re, sys, time, json, fcntl, shutil, signal, logging, subprocess

SERIES_REMOTE = os.environ.get("RCLONE_REMOTE", "gdrive:小红书视频工作流/裸眼3D大系列-第一批25条")
BGM_REMOTE = os.environ.get("BGM_REMOTE", "gdrive:小红书视频工作流/_BGM库")
COLAB_BIN = os.environ.get("COLAB_BIN", os.path.expanduser("~/.local/bin/colab"))
POLL_INTERVAL = int(os.environ.get("POLL_INTERVAL", "180"))
GPU_PRIORITY = [g.strip() for g in os.environ.get("COLAB_GPU_PRIORITY", "L4,T4").split(",") if g.strip()]
MAX_EP_FAILURES = int(os.environ.get("MAX_EP_FAILURES", "2"))
MAX_BATCH_SIZE = int(os.environ.get("MAX_BATCH_SIZE", "3"))
EXEC_TIMEOUT_SEC = int(os.environ.get("EXEC_TIMEOUT_SEC", "3600"))

APP_DIR = os.path.expanduser("~/xiaohongshu-planb")
PLAN_B_SCRIPT = os.path.join(APP_DIR, "plan_b_render_nodrivemount.py")
STAGE_ROOT = "/tmp/planb_stage"
STATE_FILE = os.path.join(APP_DIR, "watcher_state.json")
LOG_FILE = os.path.join(APP_DIR, "watcher.log")
LOCK_FILE = "/tmp/xiaohongshu_planb_watcher.lock"

os.makedirs(APP_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler(sys.stdout)],
)

ACTIVE_SESSION = None

def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"failures": {}, "quarantined": []}

def save_state(state):
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    os.replace(tmp, STATE_FILE)

def stop_session_safe(session_name):
    if not session_name:
        return
    logging.info(f"[CLEANUP] Stopping Colab session '{session_name}'...")
    try:
        subprocess.run([COLAB_BIN, "stop", "-s", session_name], timeout=60, check=False, capture_output=True)
    except Exception as e:
        logging.error(f"[CLEANUP] Error stopping '{session_name}': {e}")

def cleanup_orphan_sessions():
    try:
        res = subprocess.run([COLAB_BIN, "sessions"], text=True, capture_output=True, timeout=30)
        for line in (res.stdout or "").splitlines():
            for tok in line.split():
                if tok.startswith("planb-"):
                    logging.warning(f"[ORPHAN] Terminating leftover session '{tok}'.")
                    stop_session_safe(tok)
    except Exception as e:
        logging.warning(f"[ORPHAN] Could not list sessions: {e}")

def handle_shutdown(signum, _frame):
    logging.warning(f"[SIGNAL] Signal {signum} received. Releasing active Colab session...")
    stop_session_safe(ACTIVE_SESSION)
    sys.exit(0)

signal.signal(signal.SIGTERM, handle_shutdown)
signal.signal(signal.SIGINT, handle_shutdown)

def acquire_single_instance_lock():
    fp = open(LOCK_FILE, "w")
    try:
        fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fp.write(str(os.getpid()))
        fp.flush()
        return fp
    except BlockingIOError:
        logging.error("Another watcher instance is already running. Exiting.")
        sys.exit(1)

def scan_pending_episodes(quarantined):
    out = subprocess.check_output(
        ["rclone", "lsjson", "--recursive", "--files-only", SERIES_REMOTE],
        text=True,
        timeout=90,
    )
    items = json.loads(out)
    raw_map, done_eps = {}, set()
    for it in items:
        name = it.get("Name", "")
        path = it.get("Path", "")
        folder = os.path.dirname(path)
        if name.endswith("-初版成片.mp4") and name.startswith("3D-"):
            raw_map[name.split("-初版成片.mp4")[0]] = folder
        elif name.endswith("-最终剪辑版-B块-PlanB.mp4") and name.startswith("3D-"):
            done_eps.add(name.split("-最终剪辑版-B块-PlanB.mp4")[0])
    return [(ep, raw_map[ep]) for ep in sorted(raw_map.keys()) if ep not in done_eps and ep not in quarantined]

def list_remote_bgm_tracks():
    try:
        out = subprocess.check_output(
            ["rclone", "lsjson", "--recursive", "--files-only", BGM_REMOTE],
            text=True,
            timeout=60,
        )
        items = json.loads(out)
        return sorted([it["Path"] for it in items if it.get("Name", "").lower().endswith((".mp3", ".wav"))])
    except Exception as e:
        logging.warning(f"Could not list remote BGM tracks: {e}")
        return []

def allocate_colab_gpu_session(session_name):
    last_err = None
    for gpu in GPU_PRIORITY:
        logging.info(f"Requesting Colab {gpu} session '{session_name}'...")
        try:
            res = subprocess.run(
                [COLAB_BIN, "new", "-s", session_name, "--gpu", gpu],
                text=True,
                capture_output=True,
                timeout=120,
            )
            if res.returncode == 0:
                logging.info(f"[GPU-ALLOCATED] Session '{session_name}' allocated on {gpu}.")
                return gpu
            err_msg = (res.stderr or res.stdout or "").strip()
        except subprocess.TimeoutExpired:
            err_msg = "colab new timed out (120s)"
        logging.warning(f"[GPU-UNAVAILABLE] Colab {gpu} failed: {err_msg[:300]}")
        stop_session_safe(session_name)
        last_err = f"{gpu}: {err_msg}"
        time.sleep(3)
    raise RuntimeError(f"CAPACITY_UNAVAILABLE: {last_err}")

def run_gpu_batch(pending_pairs, state):
    global ACTIVE_SESSION
    cleanup_orphan_sessions()
    if os.path.exists(STAGE_ROOT):
        shutil.rmtree(STAGE_ROOT)
    os.makedirs(STAGE_ROOT, exist_ok=True)

    bgm_tracks = list_remote_bgm_tracks()
    staged_eps = []
    for ep, folder in pending_pairs:
        ep_dir = os.path.join(STAGE_ROOT, folder)
        os.makedirs(ep_dir, exist_ok=True)
        subprocess.run(
            ["rclone", "copy", f"{SERIES_REMOTE}/{folder}", ep_dir,
             "--include", f"{ep}-初版成片.mp4",
             "--include", "planb_config.json",
             "--include", "*.md",
             "--include", "*.txt"],
            timeout=180,
            check=True,
        )
        if bgm_tracks:
            m_num = re.search(r"(\d+)$", ep)
            idx = int(m_num.group(1)) if m_num else 0
            bgm_rel = bgm_tracks[idx % len(bgm_tracks)]
            bgm_dir = os.path.join(STAGE_ROOT, "_bgm")
            os.makedirs(bgm_dir, exist_ok=True)
            subprocess.run(
                ["rclone", "copyto", f"{BGM_REMOTE}/{bgm_rel}", os.path.join(bgm_dir, f"{ep}_bgm{os.path.splitext(bgm_rel)[1]}")],
                timeout=120,
                check=False,
            )
        staged_eps.append((ep, folder))

    stage_tar = "/tmp/planb_inputs.tar"
    subprocess.run(["tar", "-cf", stage_tar, "-C", STAGE_ROOT, "."], check=True)

    session_name = f"planb-{int(time.time())}"
    allocated_gpu = None
    ep_ids = [e for e, _ in staged_eps]
    try:
        allocated_gpu = allocate_colab_gpu_session(session_name)
        ACTIVE_SESSION = session_name

        subprocess.run([COLAB_BIN, "upload", "-s", session_name, PLAN_B_SCRIPT, "/content/plan_b_render_nodrivemount.py"], timeout=120, check=True)
        subprocess.run([COLAB_BIN, "upload", "-s", session_name, stage_tar, "/content/planb_inputs.tar"], timeout=180, check=True)

        ep_args = " ".join(ep_ids)
        cmd_code = (
            "import os, subprocess, sys\n"
            "os.makedirs('/content/job', exist_ok=True)\n"
            "subprocess.run(['tar', '-xf', '/content/planb_inputs.tar', '-C', '/content/job'], check=True)\n"
            f"subprocess.run([sys.executable, '/content/plan_b_render_nodrivemount.py', '--base-dir', '/content/job', '--bgm-dir', '/content/job/_bgm', '--episodes'] + '{ep_args}'.split(), check=True)\n"
            "subprocess.run(['tar', '-cf', '/content/planb_outputs.tar', '-C', '/content/job', '.'], check=True)\n"
        )
        res = subprocess.run(
            [COLAB_BIN, "exec", "-s", session_name, "--timeout", str(EXEC_TIMEOUT_SEC)],
            input=cmd_code,
            text=True,
            capture_output=True,
            timeout=EXEC_TIMEOUT_SEC + 120,
            check=True,
        )
        logging.info(f"[{allocated_gpu}] Render succeeded for {ep_ids}:\n{res.stdout[-2500:]}")

        out_tar = "/tmp/planb_outputs.tar"
        subprocess.run([COLAB_BIN, "download", "-s", session_name, "/content/planb_outputs.tar", out_tar], timeout=300, check=True)
        stop_session_safe(session_name)
        ACTIVE_SESSION = None

        out_dir = "/tmp/planb_out_unpack"
        if os.path.exists(out_dir):
            shutil.rmtree(out_dir)
        os.makedirs(out_dir, exist_ok=True)
        subprocess.run(["tar", "-xf", out_tar, "-C", out_dir], check=True)

        for ep, folder in staged_eps:
            local_folder = os.path.join(out_dir, folder)
            subprocess.run(
                ["rclone", "copy", local_folder, f"{SERIES_REMOTE}/{folder}",
                 "--include", f"{ep}-最终剪辑版-B块-PlanB.mp4",
                 "--include", f"{ep}-封面底图-PlanB.jpg"],
                timeout=300,
                check=True,
            )
            state["failures"].pop(ep, None)
        save_state(state)
        return "OK"
    except RuntimeError as e:
        if "CAPACITY_UNAVAILABLE" in str(e):
            logging.warning(f"All GPUs unavailable (503): {e}")
            return "CAPACITY"
        raise
    except Exception as e:
        logging.error(f"Batch failed for {ep_ids} (gpu={allocated_gpu}): {e}")
        for ep in ep_ids:
            cnt = state["failures"].get(ep, 0) + 1
            state["failures"][ep] = cnt
            if cnt >= MAX_EP_FAILURES and ep not in state["quarantined"]:
                state["quarantined"].append(ep)
                logging.error(f"[CIRCUIT-BREAKER] Quarantined {ep} after {cnt} failures.")
        save_state(state)
        return "ERROR"
    finally:
        stop_session_safe(session_name)
        ACTIVE_SESSION = None

def main():
    _lock = acquire_single_instance_lock()
    cleanup_orphan_sessions()
    logging.info("Zero-DriveMount Plan B Watcher v3 started (poll=%ds, gpu=%s).", POLL_INTERVAL, GPU_PRIORITY)
    backoff_steps = [300, 900, 1800]
    cap_miss_streak = 0

    while True:
        sleep_sec = POLL_INTERVAL
        try:
            state = load_state()
            pending = scan_pending_episodes(state.get("quarantined", []))
            if pending:
                logging.info(f"Detected pending episodes: {[e for e, _ in pending]}")
                status = run_gpu_batch(pending[:MAX_BATCH_SIZE], state)
                if status == "CAPACITY":
                    sleep_sec = backoff_steps[min(cap_miss_streak, len(backoff_steps) - 1)]
                    cap_miss_streak += 1
                    logging.info(f"[BACKOFF] L4 & T4 unavailable. Sleeping {sleep_sec}s.")
                else:
                    cap_miss_streak = 0
            else:
                cap_miss_streak = 0
        except Exception as e:
            logging.error(f"Poll error: {e}")
            sleep_sec = max(POLL_INTERVAL, 300)
        time.sleep(sleep_sec)

if __name__ == "__main__":
    main()

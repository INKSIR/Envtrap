import datetime, pathlib, socket, subprocess, json, os

def _git_info() -> tuple[str, bool]:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.call(["git", "diff-index", "--quiet", "HEAD", "--"]) != 0
        return sha[:7], dirty
    except Exception:
        return "nogit", False

def make_run_root(base_dir: str, tag: str = "") -> pathlib.Path:
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    host = socket.gethostname().split(".")[0]
    sha, dirty = _git_info()
    run_id = f"{ts}-{host}-{sha}{'.dirty' if dirty else ''}"
    if tag:
        run_id += f"-{tag}"
    run_root = pathlib.Path(base_dir) / run_id
    run_root.mkdir(parents=True, exist_ok=False)


    latest = pathlib.Path(base_dir) / "latest"
    try:
        if latest.exists() or latest.is_symlink():
            latest.unlink()
        latest.symlink_to(run_root, target_is_directory=True)
    except Exception:
        pass
    return run_root

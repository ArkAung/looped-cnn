#!/usr/bin/env python3
"""Push, monitor, and download Kaggle GPU kernel runs for looped-cnn."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


REPO_URL = "https://github.com/ArkAung/looped-cnn.git"
USERNAME = "arkaung"

JOBS = {
    "act2_mazes": {
        "slug": "looped-cnn-act-2-mazes",
        "title": "Looped CNN Act 2 Mazes",
        "command": (
            "python scripts/run_act2.py "
            "--data-dir /kaggle/working/data "
            "--output-dir /kaggle/working/out "
            "--ckpt-dir /kaggle/working/ckpt "
            "--epochs-normal 40 --epochs-looped 60 "
            "--train-count 8000 --test-count 200"
        ),
    },
    "act1_main": {
        "slug": "looped-cnn-act-1-main",
        "title": "Looped CNN Act 1 Main",
        "command": (
            "python scripts/run_act1.py "
            "--mode main --epochs 50 --batch-size 128 "
            "--data-dir /kaggle/working/data "
            "--output-dir /kaggle/working/out "
            "--ckpt-dir /kaggle/working/ckpt"
        ),
    },
    "act1_ablations": {
        "slug": "looped-cnn-act-1-ablations",
        "title": "Looped CNN Act 1 Ablations",
        "command": (
            "python scripts/run_act1.py "
            "--mode ablations --epochs 50 --batch-size 128 "
            "--data-dir /kaggle/working/data "
            "--output-dir /kaggle/working/out "
            "--ckpt-dir /kaggle/working/ckpt"
        ),
    },
}


def kaggle_env() -> dict[str, str]:
    env = os.environ.copy()
    if "KAGGLE_CREDENTIALS" in env and "KAGGLE_API_TOKEN" not in env:
        env["KAGGLE_API_TOKEN"] = env["KAGGLE_CREDENTIALS"]
    return env


def run_kaggle(args: list[str]) -> subprocess.CompletedProcess:
    kaggle_bin = Path(".venv/bin/kaggle")
    cmd = [str(kaggle_bin) if kaggle_bin.exists() else "kaggle", *args]
    return subprocess.run(cmd, env=kaggle_env(), text=True, capture_output=True)


def make_runner_script(command: str) -> str:
    return f"""import os, subprocess, sys, shutil
from pathlib import Path

print("=== Environment Diagnostics ===")
subprocess.run(["nvidia-smi"], check=False)
import torch
print("PyTorch:", torch.__version__, "CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

work = Path("/kaggle/working")
repo = work / "repo"
if repo.exists():
    shutil.rmtree(repo)

subprocess.run(["git", "clone", "--depth", "1", "{REPO_URL}", str(repo)], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxscript", "onnxruntime"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(repo), "--no-deps"], check=True)

env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
cmd = {command!r}
print("=== Running:", cmd)
subprocess.run(cmd, shell=True, cwd=str(repo), env=env, check=True)

out_dir = work / "out"
print("=== Output files ===")
for p in sorted(out_dir.rglob("*")):
    if p.is_file():
        print(f"  {{p.relative_to(out_dir)}} ({{p.stat().st_size / 1024:.1f}} KB)")

# Clean up raw datasets & checkpoints from working dir so Kaggle output stays small and fast
for cleanup in (repo, work / "data", work / "ckpt"):
    if cleanup.exists():
        shutil.rmtree(cleanup, ignore_errors=True)
"""


def cmd_push(job_name: str) -> None:
    job = JOBS[job_name]
    stage = Path("tmp_kaggle") / job_name
    stage.mkdir(parents=True, exist_ok=True)
    script_path = stage / "run.py"
    script_path.write_text(make_runner_script(job["command"]), encoding="utf-8")

    meta = {
        "id": f"{USERNAME}/{job['slug']}",
        "title": job["title"],
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (stage / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    res = run_kaggle(["kernels", "push", "-p", str(stage)])
    print(res.stdout)
    if res.returncode != 0:
        print(res.stderr, file=sys.stderr)
        sys.exit(res.returncode)


def cmd_status(job_name: str) -> None:
    job = JOBS[job_name]
    res = run_kaggle(["kernels", "status", f"{USERNAME}/{job['slug']}"])
    print(res.stdout.strip())
    if res.stderr.strip():
        print(res.stderr.strip(), file=sys.stderr)


def cmd_download(job_name: str, dest: str) -> None:
    job = JOBS[job_name]
    dest_path = Path(dest)
    dest_path.mkdir(parents=True, exist_ok=True)
    res = run_kaggle(["kernels", "output", f"{USERNAME}/{job['slug']}", "-p", str(dest_path)])
    print(res.stdout.strip())
    if res.returncode != 0:
        print(res.stderr.strip(), file=sys.stderr)
        sys.exit(res.returncode)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    p_push = sub.add_parser("push")
    p_push.add_argument("job", choices=list(JOBS.keys()))
    p_stat = sub.add_parser("status")
    p_stat.add_argument("job", choices=list(JOBS.keys()))
    p_dl = sub.add_parser("download")
    p_dl.add_argument("job", choices=list(JOBS.keys()))
    p_dl.add_argument("--dest", default="tmp_kaggle/outputs")

    args = parser.parse_args()
    if args.action == "push":
        cmd_push(args.job)
    elif args.action == "status":
        cmd_status(args.job)
    elif args.action == "download":
        cmd_download(args.job, args.dest)


if __name__ == "__main__":
    main()

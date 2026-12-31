#!/usr/bin/env python3
"""Push, monitor, and download Kaggle GPU (T4 x2) kernel runs for looped-cnn."""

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
        "kind": "act2",
        "command": (
            "python scripts/run_act2.py "
            "--data-dir /kaggle/working/data "
            "--output-dir /kaggle/working/out "
            "--ckpt-dir /kaggle/working/ckpt "
            "--epochs-normal 20 --epochs-looped 40 "
            "--batch-size 256 --train-count 8000 --test-count 200"
        ),
    },
    "act1_main": {
        "slug": "looped-cnn-act-1-main",
        "title": "Looped CNN Act 1 Main",
        "kind": "act1_main",
        "split_0": "iso_cnn_shallow,iso_cnn_deep,iso_cnn_looped_1x8,iso_cnn_looped_2x4",
        "split_1": "pyr_resnet_normal,pyr_resnet_looped,vit_deep,vit_looped",
        "command": (
            "python scripts/run_act1.py "
            "--mode main --epochs 40 --batch-size 128 --cache-in-ram "
            "--data-dir /kaggle/working/data "
            "--output-dir /kaggle/working/out "
            "--ckpt-dir /kaggle/working/ckpt"
        ),
    },
    "act1_ablations": {
        "slug": "looped-cnn-act-1-ablations",
        "title": "Looped CNN Act 1 Ablations",
        "kind": "act1_ablations",
        "split_0": "abl_baseline_ln_inj_prog,abl_batchnorm_trap,abl_no_input_injection",
        "split_1": "abl_final_loss_only,abl_step_embed",
        "command": (
            "python scripts/run_act1.py "
            "--mode ablations --epochs 40 --batch-size 128 --cache-in-ram "
            "--data-dir /kaggle/working/data "
            "--output-dir /kaggle/working/out "
            "--ckpt-dir /kaggle/working/ckpt"
        ),
    },
    "act1_internals": {
        "slug": "looped-cnn-act-1-internals",
        "title": "Looped CNN Act 1 Internals",
        "kind": "act1_internals",
        "command": (
            "python scripts/run_act1_internals.py "
            "--epochs 40 --batch-size 128 --cache-in-ram "
            "--data-dir /kaggle/working/data "
            "--output-dir /kaggle/working/out"
        ),
    },
    "act1_compare": {
        "slug": "looped-cnn-act-1-compare",
        "title": "Looped CNN Act 1 Compare",
        "kind": "act1_compare",
        "command": (
            "python scripts/run_act1_compare.py "
            "--epochs 40 --batch-size 128 --cache-in-ram "
            "--data-dir /kaggle/working/data "
            "--output-dir /kaggle/working/out"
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


def make_runner_script(job: dict) -> str:
    cmd = job["command"]
    kind = job["kind"]
    split_0 = job.get("split_0", "")
    split_1 = job.get("split_1", "")

    return f"""import json, os, shutil, subprocess, sys, time
from pathlib import Path
import torch

print("=== Environment Diagnostics ===")
subprocess.run(["nvidia-smi"], check=False)
n_gpu = torch.cuda.device_count()
print("PyTorch:", torch.__version__, "CUDA:", torch.cuda.is_available(), "GPUs:", n_gpu)
assert torch.cuda.is_available(), "CUDA GPU is required; refusing to run silently on CPU!"
for i in range(n_gpu):
    print(f"  GPU {{i}}: {{torch.cuda.get_device_name(i)}}")

work = Path("/kaggle/working")
repo = work / "repo"
if repo.exists():
    shutil.rmtree(repo)

t0 = time.time()
subprocess.run(["git", "clone", "--depth", "1", "{REPO_URL}", str(repo)], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxscript", "onnxruntime"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(repo), "--no-deps"], check=True)
print(f"Setup finished in {{time.time() - t0:.1f}}s")

out_dir = work / "out"
out_dir.mkdir(parents=True, exist_ok=True)
kind = {kind!r}
base_cmd = {cmd!r}

if kind in ("act1_main", "act1_ablations") and n_gpu >= 2:
    # Pre-download and build shared uint8 tensor cache once so both GPU workers load in <1s
    sys.path.insert(0, str(repo))
    from looped_vision.data.imagenette import build_imagenette_loaders
    build_imagenette_loaders("/kaggle/working/data", image_size=128, batch_size=128, cache_in_ram=True)
    print(f"Shared tensor cache ready at {{time.time() - t0:.1f}}s")

    o0 = work / "out_g0"
    o1 = work / "out_g1"
    o0.mkdir(parents=True, exist_ok=True)
    o1.mkdir(parents=True, exist_ok=True)
    c0 = base_cmd.replace("/kaggle/working/out", str(o0)) + f" --model-ids {split_0}"
    c1 = base_cmd.replace("/kaggle/working/out", str(o1)) + f" --model-ids {split_1}"

    env0 = os.environ.copy(); env0["CUDA_VISIBLE_DEVICES"] = "0"; env0["PYTHONUNBUFFERED"] = "1"
    env1 = os.environ.copy(); env1["CUDA_VISIBLE_DEVICES"] = "1"; env1["PYTHONUNBUFFERED"] = "1"
    print("=== Launching 2 parallel T4 workers ===")
    print("  GPU 0:", c0)
    print("  GPU 1:", c1)
    p0 = subprocess.Popen(c0, shell=True, cwd=str(repo), env=env0)
    p1 = subprocess.Popen(c1, shell=True, cwd=str(repo), env=env1)
    rc0, rc1 = p0.wait(), p1.wait()
    if rc0 != 0 or rc1 != 0:
        raise RuntimeError(f"Worker failed: rc0={{rc0}}, rc1={{rc1}}")

    # Merge outputs cleanly into /kaggle/working/out
    if kind == "act1_main":
        d0 = json.loads((o0 / "act1_benchmarks.json").read_text())
        d1 = json.loads((o1 / "act1_benchmarks.json").read_text())
        d0["models"] = d0["models"] + d1["models"]
        (out_dir / "act1_benchmarks.json").write_text(json.dumps(d0, separators=(",", ":")))

        s0 = json.loads((o0 / "act1_samples.json").read_text())
        s1 = json.loads((o1 / "act1_samples.json").read_text())
        s0["models"].update(s1["models"])
        (out_dir / "act1_samples.json").write_text(json.dumps(s0, separators=(",", ":")))

        if (o0 / "samples").exists():
            shutil.copytree(o0 / "samples", out_dir / "samples", dirs_exist_ok=True)
        shutil.copy2(o0 / "meta.json", out_dir / "meta.json")
    else:
        d0 = json.loads((o0 / "act1_ablations.json").read_text())
        d1 = json.loads((o1 / "act1_ablations.json").read_text())
        d0["ablations"] = d0["ablations"] + d1["ablations"]
        (out_dir / "act1_ablations.json").write_text(json.dumps(d0, separators=(",", ":")))
        shutil.copy2(o0 / "meta.json", out_dir / "meta.json")
    for p in (o0, o1):
        shutil.rmtree(p, ignore_errors=True)
elif kind == "act1_internals" and n_gpu >= 2:
    # Pre-build shared uint8 tensor cache once so both GPU workers start immediately
    sys.path.insert(0, str(repo))
    from looped_vision.data.imagenette import build_imagenette_loaders
    build_imagenette_loaders("/kaggle/working/data", image_size=128, batch_size=128, cache_in_ram=True)
    print(f"Shared tensor cache ready at {{time.time() - t0:.1f}}s")

    ckpt_dir = work / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    c0 = base_cmd + f" --model iso_cnn_looped_1x8 --train-only --ckpt-dir {{ckpt_dir}}"
    c1 = base_cmd + f" --model vit_looped --train-only --ckpt-dir {{ckpt_dir}}"

    env0 = os.environ.copy(); env0["CUDA_VISIBLE_DEVICES"] = "0"; env0["PYTHONUNBUFFERED"] = "1"
    env1 = os.environ.copy(); env1["CUDA_VISIBLE_DEVICES"] = "1"; env1["PYTHONUNBUFFERED"] = "1"
    print("=== Launching 2 parallel T4 internals workers ===")
    print("  GPU 0:", c0)
    print("  GPU 1:", c1)
    p0 = subprocess.Popen(c0, shell=True, cwd=str(repo), env=env0)
    p1 = subprocess.Popen(c1, shell=True, cwd=str(repo), env=env1)
    rc0, rc1 = p0.wait(), p1.wait()
    if rc0 != 0 or rc1 != 0:
        raise RuntimeError(f"Internals worker failed: rc0={{rc0}}, rc1={{rc1}}")

    merge_cmd = base_cmd + f" --merge-ckpts --ckpt-dir {{ckpt_dir}}"
    print("=== Merging checkpoints & extracting shared microscope ===")
    print(" ", merge_cmd)
    subprocess.run(merge_cmd, shell=True, cwd=str(repo), env=env0, check=True)
elif kind == "act1_compare" and n_gpu >= 2:
    sys.path.insert(0, str(repo))
    from looped_vision.data.imagenette import build_imagenette_loaders
    build_imagenette_loaders("/kaggle/working/data", image_size=128, batch_size=128, cache_in_ram=True)
    print(f"Shared tensor cache ready at {{time.time() - t0:.1f}}s")

    ckpt_dir = work / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    c0 = base_cmd + f" --mode deep --ckpt-dir {{ckpt_dir}}"
    c1 = base_cmd + f" --mode stabilized --ckpt-dir {{ckpt_dir}}"

    env0 = os.environ.copy(); env0["CUDA_VISIBLE_DEVICES"] = "0"; env0["PYTHONUNBUFFERED"] = "1"
    env1 = os.environ.copy(); env1["CUDA_VISIBLE_DEVICES"] = "1"; env1["PYTHONUNBUFFERED"] = "1"
    print("=== Launching 2 parallel T4 compare workers ===")
    print("  GPU 0:", c0)
    print("  GPU 1:", c1)
    p0 = subprocess.Popen(c0, shell=True, cwd=str(repo), env=env0)
    p1 = subprocess.Popen(c1, shell=True, cwd=str(repo), env=env1)
    rc0, rc1 = p0.wait(), p1.wait()
    if rc0 != 0 or rc1 != 0:
        raise RuntimeError(f"Compare worker failed: rc0={{rc0}}, rc1={{rc1}}")

    merge_cmd = base_cmd + f" --mode merge --ckpt-dir {{ckpt_dir}}"
    print("=== Merging act1_compare.json ===")
    subprocess.run(merge_cmd, shell=True, cwd=str(repo), env=env0, check=True)
else:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    print("=== Running single-GPU:", base_cmd)
    subprocess.run(base_cmd, shell=True, cwd=str(repo), env=env, check=True)

print("=== Output files ===")
for p in sorted(out_dir.rglob("*")):
    if p.is_file():
        print(f"  {{p.relative_to(out_dir)}} ({{p.stat().st_size / 1024:.1f}} KB)")

for cleanup in (repo, work / "data", work / "ckpt"):
    if cleanup.exists():
        shutil.rmtree(cleanup, ignore_errors=True)
print(f"TOTAL_ELAPSED_S={{time.time() - t0:.1f}}")
"""


def cmd_push(job_name: str, timeout: int = 7200) -> None:
    job = JOBS[job_name]
    stage = Path("tmp_kaggle") / job_name
    stage.mkdir(parents=True, exist_ok=True)
    script_path = stage / "run.py"
    script_path.write_text(make_runner_script(job), encoding="utf-8")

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

    res = run_kaggle(["kernels", "push", "-p", str(stage), "--accelerator", "NvidiaTeslaT4", "-t", str(timeout)])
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
    if res.stderr.strip():
        print(res.stderr.strip(), file=sys.stderr)
        sys.exit(res.returncode)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    p_push = sub.add_parser("push")
    p_push.add_argument("job", choices=list(JOBS.keys()))
    p_push.add_argument("--timeout", type=int, default=7200)
    p_stat = sub.add_parser("status")
    p_stat.add_argument("job", choices=list(JOBS.keys()))
    p_dl = sub.add_parser("download")
    p_dl.add_argument("job", choices=list(JOBS.keys()))
    p_dl.add_argument("--dest", default="tmp_kaggle/outputs")

    args = parser.parse_args()
    if args.action == "push":
        cmd_push(args.job, timeout=args.timeout)
    elif args.action == "status":
        cmd_status(args.job)
    elif args.action == "download":
        cmd_download(args.job, args.dest)


if __name__ == "__main__":
    main()

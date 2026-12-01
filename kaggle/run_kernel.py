"""Headless Kaggle runner (script kernel), an alternative to s2r_kaggle.ipynb for `kaggle kernels push`.

The code dataset (dist/s2r_code.zip from scripts/pack_for_kaggle.sh) is attached as input. Settings are read from
kaggle/kernel_job.json inside the code (written by the launcher before packing):
    {"group": "tasks_reach", "seeds": "0 1 2 3", "n_parallel": 2, "gpus": "0 1", "profile": "", "extra": "",
     "time_limit_h": 11.0, "eval_episodes": 200, "eval_out": "results/tasks.csv"}
Everything ends up in /kaggle/working/s2r_results.zip (runs/, results/, figures/).
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

t_start = time.time()
WORK = "/kaggle/working/s2r_project"


def sh(cmd: str, check: bool = False, timeout: float | None = None) -> int:
    print(f"\n$ {cmd}", flush=True)
    try:
        return subprocess.run(cmd, shell=True, check=check, timeout=timeout, executable="/bin/bash").returncode
    except subprocess.TimeoutExpired:
        print(f"[timeout] after {timeout:.0f}s: {cmd}", flush=True)
        return -1


# ---- locate and copy the code (Kaggle usually auto-extracts the zip; fall back to unzipping it)
req = glob.glob("/kaggle/input/**/requirements.txt", recursive=True)
if req:
    shutil.copytree(os.path.dirname(req[0]), WORK, dirs_exist_ok=True)
else:
    z = glob.glob("/kaggle/input/**/*.zip", recursive=True)[0]
    zipfile.ZipFile(z).extractall(WORK)
os.chdir(WORK)
JOB = {}  # filled in by the launcher (copy of this file per kernel); else read kaggle/kernel_job.json
job = JOB or json.load(open("kaggle/kernel_job.json"))
print("job:", job, flush=True)
sh("find . -name '*.sh' -o -name '*.py' -o -name '*.yaml' | xargs sed -i 's/\r$//'; chmod +x scripts/*.sh; nproc; nvidia-smi --query-gpu=name,memory.total --format=csv || true")

# ---- dependencies (keep Kaggle's torch)
sh('pip install -q "gymnasium>=1.0" gymnasium-robotics==1.4.2 mujoco==3.3.7 "stable-baselines3>=2.4" '
   '"sb3-contrib>=2.4" pyyaml tensorboard rich', check=True)
sh('python -c "import torch, mujoco, gymnasium_robotics; print(torch.__version__, torch.cuda.is_available(), mujoco.__version__)"',
   check=True)

# ---- training (hard wall-clock limit so that the kernel always reaches the packing step)
budget = float(job.get("time_limit_h", 11.0)) * 3600 - (time.time() - t_start) - 25 * 60  # keep 25 min for eval + zip
env = (f'PY=python PROFILE="{job.get("profile", "")}" GPUS="{job.get("gpus", "")}" '
       f'N_PARALLEL={job.get("n_parallel", 2)} SEEDS="{job["seeds"]}" EXTRA="{job.get("extra", "")}"')
sh(f"{env} scripts/run_experiments.sh {job['group']}", timeout=max(budget, 600))
sh("pkill -f scripts/train.py || true")
for log in sorted(glob.glob("runs/*/seed*.log")):
    print(f"--- tail {log}")
    sh(f"tail -n 4 '{log}'")

# ---- evaluation of every finished (or checkpointed) run + plots
runs = sorted({os.path.dirname(os.path.dirname(p)) for p in glob.glob("runs/*/seed*/model.pt")})
if runs and job.get("post"):  # custom post-processing: shell commands, {runs} = finished run dirs
    for cmd in job["post"]:
        left = float(job.get("time_limit_h", 11.0)) * 3600 - (time.time() - t_start) - 8 * 60
        sh(cmd.replace("{runs}", " ".join(runs)) + " 2>&1 | grep -v Adroit", timeout=max(left, 300))
elif runs:
    left = float(job.get("time_limit_h", 11.0)) * 3600 - (time.time() - t_start) - 8 * 60
    out = job.get("eval_out", "results/eval.csv")
    sh(f"python scripts/evaluate.py {' '.join(runs)} --domains auto --episodes {job.get('eval_episodes', 200)} "
       f"--workers 4 --out {out} 2>&1 | grep -v Adroit", timeout=max(left, 300))
    for t in ("reach", "slide"):
        rt = [r for r in runs if os.path.basename(r).startswith(t + "_")]
        if rt:
            sh(f"python scripts/plot.py curves {' '.join(rt)} --out curves_{t}.png")
    if os.path.exists(out):
        sh(f"python scripts/plot.py taskgain {out} --tasks reach slide")

# ---- pack the results
with zipfile.ZipFile("/kaggle/working/s2r_results.zip", "w", zipfile.ZIP_DEFLATED) as zf:
    for root in ("runs", "results", "figures"):
        for p in glob.glob(f"{root}/**/*", recursive=True):
            if os.path.isfile(p):
                zf.write(p)
print(f"done in {(time.time() - t_start) / 3600:.2f} h", flush=True)
shutil.rmtree(WORK, ignore_errors=True)  # keep only the zip as output
sys.exit(0)

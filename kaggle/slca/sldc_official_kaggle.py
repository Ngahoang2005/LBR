"""Run the official SLDC code (Rao et al., AAAI 2026, github.com/raoxuan98-hash/sldc, vendored in
sldc_official/ at commit 69884965) on Kaggle, on the same data, weights, seeds and class order as the
SLCA++ / LBR runs of slca_kaggle.py.

Reported numbers: beta_2-SLDC = weak-nonlinear compensation + KD, without auxiliary data (paper Table 1
rows "beta_2-SLDC"; the "+ADE" rows use auxiliary data). The official main_sldc.py turns auxiliary data on
by default (an ImageNet folder), so it is switched off here. Linear compensation (beta_1) is switched on
as well; it only adds a classifier refinement on the same backbone. Everything else is the official
default: --smart_defaults (10 tasks; epochs CIFAR 5, IN-R 10, CUB/Cars 15), LoRA rank 4, AdamW 1e-4,
batch 16, gamma_kd 1.0, gamma_norm 0.1, gamma_2 0.5, as in the README commands.

  python sldc_official_kaggle.py --datasets cars --backbone mocov3 --seeds 1993 1996 1997 --parallel 3
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slca_kaggle import (DATA, ORDER, TMP, VIT_URL, WORK, find_assets, get_data, sh)  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = f"{HERE}/sldc_official"
DSNAME = {"imagenetr": "imagenet-r", "cars": "cars196_224", "cub": "cub200_224", "cifar": "cifar100_224"}
CONV = {"in21k": "vit-b-p16-lora", "mocov3": "vit-b-p16-lora-mocov3"}
# SLDC paper (2511.09926) Table 1, beta_2-SLDC without ADE, Last-Acc / Inc-Acc
PAPER = {("cifar", "mocov3"): (85.16, 90.30), ("imagenetr", "mocov3"): (73.01, 77.96),
         ("cub", "mocov3"): (81.82, 87.60), ("cars", "mocov3"): (80.10, 85.07),
         ("cifar", "in21k"): (90.98, 94.20), ("imagenetr", "in21k"): (79.54, 83.96),
         ("cub", "in21k"): (85.85, 91.92), ("cars", "in21k"): (79.91, 85.11)}
HEADS = {"Original FC Acc": "original", "Linear FC Acc": "beta1_linear",
         "Weak Nonlinear FC Acc": "beta2_weak_nonlinear",
         "Ridge F Acc": "ridge_f", "Ridge XP Acc": "ridge_xp"}  # last two: --ridge (sldc_ridge_patch.py)


def patch(d, workers, ridge=False):
    def sub(path, old, new):
        p = f"{d}/{path}"
        s = open(p).read()
        assert old in s, (path, old)
        open(p, "w").write(s.replace(old, new))
    sub("main_sldc.py", "'--use_auxiliary_data_enhancement', type=bool, default=True",
        "'--use_auxiliary_data_enhancement', type=bool, default=False")
    sub("main_sldc.py", "'--use_linear_compensation', type=bool, default=False",
        "'--use_linear_compensation', type=bool, default=True")
    sub("models/sldc.py", "num_workers = 3\n", f"num_workers = {workers}\n")
    sub("convs/vits.py", "from safetensors.torch import load_file\n",  # only the MAE backbone needs it
        "try:\n    from safetensors.torch import load_file\nexcept ImportError:\n    load_file = None\n")
    if ridge:  # extra heads: our ridge map at f and at x' (see sldc_ridge_patch.py)
        shutil.copy(f"{HERE}/sldc_ridge_patch.py", d)
        sub("main_sldc.py", "import argparse\n", "import argparse\nimport sldc_ridge_patch  # noqa: F401\n")


def setup(assets):
    sh(f"{sys.executable} -m pip install -q --no-index --no-deps {assets}/wheels/timm-0.5.4*.whl")
    hub = f"{TMP}/torch_home/hub/checkpoints"
    os.makedirs(hub, exist_ok=True)
    w = f"{hub}/{os.path.basename(VIT_URL)}"
    if not os.path.exists(w):
        os.symlink(f"{assets}/weights/{os.path.basename(VIT_URL)}", w)
    os.environ["TORCH_HOME"] = f"{TMP}/torch_home"
    os.makedirs(f"{TMP}/data", exist_ok=True)
    sh(f"{sys.executable} -c \"import timm, torch; print('timm', timm.__version__, 'torch', torch.__version__, "
       f"torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')\"")


def run_dir(assets, tag, workers, ridge=False):
    d = f"{TMP}/sldc_runs/{tag}"  # one copy per run: the code writes cached_Gaussian_samples.pt and logs to cwd
    if os.path.isdir(d):
        shutil.rmtree(d)
    shutil.copytree(SRC, d, ignore=shutil.ignore_patterns("__pycache__"))
    patch(d, workers, ridge)
    os.symlink(f"{TMP}/data", f"{d}/data")
    moco = f"{assets}/weights/mocov3-vit-base-300ep.pth"
    if os.path.exists(moco):
        os.symlink(moco, f"{d}/mocov3-vit-base-300ep.pth")
    return d


def parse(log):
    curves = {v: [] for v in HEADS.values()}
    for line in open(log, errors="ignore"):
        if "Evaluation Results:" not in line:
            continue
        for k, v in HEADS.items():
            m = re.search(rf"(?:^|[:|] ){re.escape(k)}: ([\d.]+)%", line)
            if m:
                curves[v].append(float(m.group(1)))
    return {k: c for k, c in curves.items() if c}


def summarize(res_dir, out_md):
    rows = {}
    for f in sorted(glob.glob(f"{res_dir}/*.json")):
        r = json.load(open(f))
        for h, c in r["curves"].items():
            rows.setdefault((r["dataset"], r["backbone"], h), []).append((c[-1], sum(c) / len(c)))
    import statistics as st

    def ms(x):
        return f"{st.mean(x):.2f} ± {st.pstdev(x):.2f}" if len(x) > 1 else f"{x[0]:.2f}"
    lines = ["| dataset | backbone | head | seeds | Last | Avg | paper beta_2 Last / Avg |", "|---|---|---|---|---|---|---|"]
    for (ds, bb, h), v in sorted(rows.items()):
        p = PAPER.get((ds, bb))
        lines.append(f"| {ds} | {bb} | {h} | {len(v)} | {ms([a for a, _ in v])} | {ms([b for _, b in v])} | "
                     f"{f'{p[0]:.2f} / {p[1]:.2f}' if p and h.startswith('beta2') else ''} |")
        print(f"sldc-official\t{ds}\t{bb}\t{h}\t{len(v)}\t{ms([a for a, _ in v])}\t{ms([b for _, b in v])}", flush=True)
    open(out_md, "w").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cars"], choices=ORDER)
    ap.add_argument("--backbone", nargs="+", default=["mocov3"], choices=["in21k", "mocov3"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1993, 1996, 1997])
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--extra", nargs="*", default=[], help="extra main_sldc.py arguments, e.g. --gamma_2=0.1")
    ap.add_argument("--tag", default="")
    ap.add_argument("--ridge", action="store_true", help="add the ridge heads at f and x' (sldc_ridge_patch.py)")
    ap.add_argument("--budget-hours", type=float, default=11.3)
    a = ap.parse_args()

    t0 = time.time()
    deadline = t0 + a.budget_hours * 3600
    run_hours = []
    assets = find_assets()
    assert assets, "slca_assets not found: attach the output of the --prepare notebook as an input"
    os.makedirs(TMP, exist_ok=True)
    setup(assets)
    jobs = [(b, d, s) for b in a.backbone for d in sorted(a.datasets, key=ORDER.index) for s in a.seeds]
    for d in dict.fromkeys(j[1] for j in jobs):
        get_data(d, assets)
    res_dir, out_dir = f"{WORK}/sldc_results", f"{WORK}/sldc_stdout"
    for x in (res_dir, out_dir):
        os.makedirs(x, exist_ok=True)
    workers = max(4, min(16, (os.cpu_count() or 8) // max(1, a.parallel) - 2))
    lock, queue, status = threading.Lock(), list(jobs), {}

    def worker():
        while True:
            with lock:
                if not queue:
                    return
                bb, ds, seed = queue.pop(0)
            tag = f"sldc{'-' + a.tag if a.tag else ''}_{ds}_{bb}_s{seed}"
            need = max([1800] + [1.15 * h * 3600 for h in run_hours])
            if deadline - time.time() < need:
                status[tag] = f"not started (no time left, need {need / 3600:.1f} h)"
                continue
            with lock:
                d = run_dir(assets, tag, workers, a.ridge)
            cmd = [sys.executable, "main_sldc.py", f"--dataset={DSNAME[ds]}", f"--convnet_type={CONV[bb]}",
                   "--gamma_norm=0.1", "--gamma_kd=1.0", "--smart_defaults", "--seed", str(seed)] + a.extra
            log = f"{out_dir}/{tag}.txt"
            print(f"[run] start {tag}: {' '.join(cmd[1:])}", flush=True)
            t1 = time.time()
            with open(log, "w") as f:
                rc = subprocess.run(cmd, cwd=d, stdout=f, stderr=subprocess.STDOUT,
                                    env=dict(os.environ, PYTHONUNBUFFERED="1")).returncode
            hours = (time.time() - t1) / 3600
            run_hours.append(hours)
            curves = parse(log)
            c = curves.get("beta2_weak_nonlinear", [])
            if rc == 0 and len(c) >= 10:
                json.dump({"dataset": ds, "backbone": bb, "seed": seed, "curves": curves, "cmd": cmd[1:],
                           "hours": hours}, open(f"{res_dir}/{tag}.json", "w"))
                status[tag] = f"done: beta2 Last {c[-1]:.2f}, Avg {sum(c) / len(c):.2f}"
            else:
                status[tag] = f"FAILED rc={rc}, {len(c)} tasks, see sldc_stdout/{tag}.txt"
                print("".join(open(log, errors="ignore").readlines()[-30:]), flush=True)
            print(f"[run] {tag}: {status[tag]} ({hours:.2f} h)", flush=True)

    threads = [threading.Thread(target=worker) for _ in range(max(1, a.parallel))]
    for i, t in enumerate(threads):
        t.start()
        if i + 1 < len(threads):
            time.sleep(20)
    while any(t.is_alive() for t in threads):
        time.sleep(300)
        print(f"[alive] {(time.time() - t0) / 3600:.2f} h, status so far: {status}", flush=True)
    print("\n[status]", json.dumps(status, indent=1))
    summarize(res_dir, f"{WORK}/sldc_results.md")
    print(f"[total] {(time.time() - t0) / 3600:.2f} h")


if __name__ == "__main__":
    main()

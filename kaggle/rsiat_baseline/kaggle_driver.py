"""Kaggle driver: set up the original RSIAT, fetch the data, run the paper's
configs with checkpoint/resume, and print a table against the paper.

In a Kaggle notebook (GPU + Internet on):
    !git clone -q -b <branch> https://github.com/Ngahoang2005/LBR /tmp/LBR
    %run /tmp/LBR/kaggle/rsiat_baseline/kaggle_driver.py --datasets imageneta cub --parallel 2

To resume after a 12h session: add the previous version's output as an input
of the notebook; checkpoints found under /kaggle/input/**/ckpt are used.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RSIAT_URL = "https://github.com/zjrzjrz/RSIAT"
RSIAT_COMMIT = "9401303cb06b02a99c1a27773fb298674355ab7c"  # pinned, 2026-06-16
WORK = "/kaggle/working"
TMP = "/tmp/rsiat"
RSIAT_DIR = os.path.join(WORK, "RSIAT")
DATA_DIR = os.path.join(TMP, "datasets")

CONFIGS = {  # dataset -> original config file
    "cifar224": "exps/adapter_cifar224.json",
    "imagenetr": "exps/adapter_imagenetr.json",
    "imageneta": "exps/adapter_imageneta.json",
    "omnibenchmark": "exps/adapter_omnibench.json",
    "cub": "exps/adapter_cub.json",
    "vtab": "exps/adapter_vtab.json",
}
# folder name expected by data/data.py, Google Drive id and OneDrive link (from LAMDA-PILOT README)
DATA = {
    "imagenetr": ("imagenet-r", "1SG4TbiL8_DooekztyCVK8mPmfhMo8fkR",
                  "https://entuedu-my.sharepoint.com/:u:/g/personal/n2207876b_e_ntu_edu_sg/EU4jyLL29CtBsZkB6y-JSbgBzWF5YHhBAUz1Qw8qM2954A?e=hlWpNW"),
    "imageneta": ("imagenet-a", "19l52ua_vvTtttgVRziCZJjal0TPE9f2p",
                  "https://entuedu-my.sharepoint.com/:u:/g/personal/n2207876b_e_ntu_edu_sg/ERYi36eg9b1KkfEplgFTW3gBg1otwWwkQPSml0igWBC46A?e=NiTUkL"),
    "cub": ("cub", "1XbUpnWpJPnItt5zQ6sHJnsjPncnNLvWb",
            "https://entuedu-my.sharepoint.com/:u:/g/personal/n2207876b_e_ntu_edu_sg/EVV4pT9VJ9pBrVs2x0lcwd0BlVQCtSrdbLVfhuajMry-lA?e=L6Wjsc"),
    "omnibenchmark": ("omnibenchmark", "1AbCP3zBMtv_TDXJypOCnOgX8hJmvJm3u",
                      "https://entuedu-my.sharepoint.com/:u:/g/personal/n2207876b_e_ntu_edu_sg/EcoUATKl24JFo3jBMnTV2WcBwkuyBH0TmCAy6Lml1gOHJA?e=eCNcoA"),
    "vtab": ("vtab", "1xUiwlnx4k0oDhYi26KL5KwrCAya-mvJ_",
             "https://entuedu-my.sharepoint.com/:u:/g/personal/n2207876b_e_ntu_edu_sg/EQyTP1nOIH5PrfhXtpPgKQ8BlEFW2Erda1t7Kdi3Al-ePw?e=Yt4RnV"),
}
ORDER = ["cifar224", "omnibenchmark", "imagenetr", "cub", "vtab", "imageneta"]  # longest first


def sh(cmd, **kw):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=True, **kw)


def setup():
    if not os.path.isdir(RSIAT_DIR):
        sh(f"git clone -q {RSIAT_URL} {RSIAT_DIR}")
    sh(f"cd {RSIAT_DIR} && git checkout -q {RSIAT_COMMIT}")
    sh(f"{sys.executable} -m pip install -q --no-deps timm==0.6.12 && "
       f"{sys.executable} -m pip install -q easydict gdown")
    # timm 0.6.12 does not import on Python >= 3.11 (mutable dataclass default); patch two lines
    import importlib.util
    spec = importlib.util.find_spec("timm")
    f = os.path.join(os.path.dirname(spec.origin), "models", "maxxvit.py")
    s = open(f).read()
    s2 = (s.replace("from dataclasses import dataclass, replace\n",
                    "from dataclasses import dataclass, replace, field\n")
          .replace("    conv_cfg: MaxxVitConvCfg = MaxxVitConvCfg()\n",
                   "    conv_cfg: MaxxVitConvCfg = field(default_factory=MaxxVitConvCfg)\n")
          .replace("    transformer_cfg: MaxxVitTransformerCfg = MaxxVitTransformerCfg()\n",
                   "    transformer_cfg: MaxxVitTransformerCfg = field(default_factory=MaxxVitTransformerCfg)\n"))
    if s2 != s:
        open(f, "w").write(s2)
    sh(f"{sys.executable} -c \"import timm, torch; print('timm', timm.__version__, 'torch', torch.__version__)\"")
    os.makedirs(DATA_DIR, exist_ok=True)
    link = os.path.join(RSIAT_DIR, "data", "datasets")
    if os.path.islink(link) or not os.path.exists(link):
        if os.path.islink(link):
            os.remove(link)
        os.symlink(DATA_DIR, link)
    shutil.copy(os.path.join(HERE, "rsiat_resumable.py"), RSIAT_DIR)


def _find_split_root(top):
    for root, dirs, _ in os.walk(top):
        if "train" in dirs and "test" in dirs:
            return root
    return None


def get_data(ds):
    if ds == "cifar224":
        return  # torchvision downloads CIFAR-100 by itself
    name, gid, onedrive = DATA[ds]
    target = os.path.join(DATA_DIR, name)
    if os.path.isdir(os.path.join(target, "train")):
        return
    for d in sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True)):  # a Kaggle dataset you attached
        if os.path.isdir(os.path.join(d, "train")) and os.path.isdir(os.path.join(d, "test")):
            os.symlink(d, target)
            print(f"[data] {ds}: using {d}")
            return
    arc = os.path.join(TMP, f"{name}.archive")
    if not os.path.exists(arc):
        try:
            sh(f"{sys.executable} -m gdown --fuzzy -O {arc} https://drive.google.com/file/d/{gid}/view")
        except subprocess.CalledProcessError:
            print(f"[data] {ds}: Google Drive failed, trying OneDrive")
            sh(f"wget -q -O {arc} '{onedrive}&download=1'")
    out = os.path.join(TMP, f"{name}_x")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    fmt = "zip" if open(arc, "rb").read(2) == b"PK" else "tar"
    shutil.unpack_archive(arc, out, format=fmt)
    root = _find_split_root(out)
    assert root, f"no train/ and test/ inside the {ds} archive"
    os.rename(root, target)
    os.remove(arc)
    n_tr = len(os.listdir(os.path.join(target, "train")))
    n_te = len(os.listdir(os.path.join(target, "test")))
    print(f"[data] {ds}: {n_tr} train classes, {n_te} test classes in {target}")


def restore_from_inputs():
    """Copy logs of a previous session (attached as input) so the log files continue."""
    ckpt_dirs = sorted(glob.glob("/kaggle/input/**/ckpt", recursive=True))
    marker = os.path.join(WORK, ".logs_restored")
    if not os.path.exists(marker):
        for d in ckpt_dirs:
            logs = os.path.join(os.path.dirname(d), "RSIAT", "logs")
            if os.path.isdir(logs):
                shutil.copytree(logs, os.path.join(RSIAT_DIR, "logs"), dirs_exist_ok=True)
        open(marker, "w").close()
    if ckpt_dirs:
        print("[resume] checkpoints found in:", ckpt_dirs)
    return ckpt_dirs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=ORDER)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1993])
    ap.add_argument("--parallel", type=int, default=1, help="jobs at once on the GPU")
    ap.add_argument("--budget-hours", type=float, default=11.3)
    ap.add_argument("--grad-ckpt", default="auto")
    a = ap.parse_args()
    os.makedirs(TMP, exist_ok=True)
    t_start = time.time()
    deadline = t_start + a.budget_hours * 3600

    setup()
    resume_dirs = restore_from_inputs()
    jobs = [(d, s) for d in sorted(a.datasets, key=ORDER.index) for s in a.seeds]
    for d in dict.fromkeys(d for d, _ in jobs):
        get_data(d)

    ckpt_dir = os.path.join(WORK, "ckpt")
    res_dir = os.path.join(WORK, "results")
    out_dir = os.path.join(WORK, "stdout")
    os.makedirs(out_dir, exist_ok=True)
    lock = threading.Lock()
    queue = list(jobs)
    status = {}

    def worker():
        while True:
            with lock:
                if not queue:
                    return
                ds, seed = queue.pop(0)
            tag = f"{ds}_s{seed}"
            if os.path.exists(os.path.join(res_dir, tag + ".json")):
                status[tag] = "done (earlier)"
                continue
            if deadline - time.time() < 1800:
                status[tag] = "not started (no time left)"
                continue
            cmd = [sys.executable, "rsiat_resumable.py", "--config", CONFIGS[ds], "--seed", str(seed),
                   "--ckpt-dir", ckpt_dir, "--results-dir", res_dir, "--deadline", str(deadline),
                   "--grad-ckpt", a.grad_ckpt, "--resume-dirs", *resume_dirs]
            print(f"[run] start {tag}", flush=True)
            with open(os.path.join(out_dir, tag + ".txt"), "a") as f:
                rc = subprocess.run(cmd, cwd=RSIAT_DIR, stdout=f, stderr=subprocess.STDOUT).returncode
            status[tag] = {0: "done", 3: "paused, resume next session"}.get(rc, f"FAILED rc={rc}, see stdout/{tag}.txt")
            print(f"[run] {tag}: {status[tag]} ({(time.time() - t_start) / 3600:.2f} h)", flush=True)

    threads = [threading.Thread(target=worker) for _ in range(max(1, a.parallel))]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        time.sleep(60)
    print_table(res_dir, status)


def print_table(res_dir, status=None):
    print("\n| run | Avg | Last | paper Avg | paper Last | min/task |")
    print("|---|---|---|---|---|---|")
    for f in sorted(glob.glob(os.path.join(res_dir, "*.json"))):
        r = json.load(open(f))
        p = r.get("paper_avg_last") or ["-", "-"]
        mins = r.get("task_minutes") or [0]
        print(f"| {r['tag']} | {r['avg']:.2f} | {r['last']:.2f} | {p[0]} | {p[1]} | {sum(mins) / len(mins):.1f} |")
    for k, v in (status or {}).items():
        print(f"[status] {k}: {v}")


if __name__ == "__main__":
    main()

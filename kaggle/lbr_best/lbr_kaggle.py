"""Run the best LBR (v2 + 4b, exps/lbr2/lbr4b_*.json, seed 1993) on Kaggle.

Same 2-notebook setup as kaggle/rsiat_baseline (GPU notebooks of the competition have no Internet):
  1) helper notebook, Internet ON, no GPU:
       !git clone -q -b claude/project-thread-6jykou https://github.com/Ngahoang2005/LBR /tmp/LBR
       %run /tmp/LBR/kaggle/lbr_best/lbr_kaggle.py --prepare
     -> output /kaggle/working/lbr_assets (LBR code, timm wheel, ViT-B/16 IN21K weights, 6 datasets).
  2) GPU notebook, Internet OFF, that output attached as input:
       import glob
       D = glob.glob('/kaggle/input/**/lbr_assets/scripts/lbr_kaggle.py', recursive=True)[0]
       %run $D --datasets cifar224 cub imageneta        # version A
       %run $D --datasets omnibenchmark imagenetr vtab  # version B
Resume: trainer.py saves logs/.../*.resume.pt after every task. If a session ends early, attach the
previous version's output as an extra input and run again: logs (with resume.pt) are copied back.
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
WORK = "/kaggle/working"
TMP = "/tmp/lbr"
LBR_DIR = os.path.join(WORK, "LBR")
DATA_DIR = os.path.join(TMP, "datasets")

CONFIGS = {
    "cifar224": "exps/lbr2/lbr4b_cifar224_s1993.json",
    "imagenetr": "exps/lbr2/lbr4b_imagenetr_s1993.json",
    "imageneta": "exps/lbr2/lbr4b_imageneta_s1993.json",
    "omnibenchmark": "exps/lbr2/lbr4b_omnibench_s1993.json",
    "cub": "exps/lbr2/lbr4b_cub_s1993.json",
    "vtab": "exps/lbr2/lbr4b_vtab_s1993.json",
}
# RSIAT paper Table 1 (Avg / Last), seed 1993
PAPER = {"cifar224": (95.15, 92.20), "imagenetr": (86.92, 82.75), "imageneta": (74.89, 66.23),
         "omnibenchmark": (86.42, 81.27), "cub": (93.99, 90.59), "vtab": (94.65, 94.69)}
DATA = {  # folder name, Google Drive id, OneDrive link (LAMDA-PILOT README)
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
VIT_URL = ("https://storage.googleapis.com/vit_models/augreg/"
           "B_16-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.0-sd_0.0.npz")


def sh(cmd):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=True)


def _download(ds, gid, onedrive, arc):
    try:
        sh(f"{sys.executable} -m gdown --fuzzy -O {arc} https://drive.google.com/file/d/{gid}/view")
    except subprocess.CalledProcessError:
        print(f"[data] {ds}: Google Drive failed, trying OneDrive", flush=True)
        sh(f"wget -q -O {arc} '{onedrive}&download=1'")


def prepare(out=os.path.join(WORK, "lbr_assets")):
    for d in ("data", "wheels", "weights"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    # LBR code (without git history and old logs), plus this script
    shutil.copytree(REPO, os.path.join(out, "LBR"), dirs_exist_ok=True, symlinks=True,
                    ignore=shutil.ignore_patterns(".git", "logs", "images", "report"))
    shutil.copytree(HERE, os.path.join(out, "scripts"), dirs_exist_ok=True)
    sh(f"{sys.executable} -m pip download -q --no-deps -d {out}/wheels timm==0.6.12 easydict")
    w = os.path.join(out, "weights", os.path.basename(VIT_URL))
    if not os.path.exists(w):
        sh(f"wget -q -O {w} {VIT_URL}")
    sh(f"{sys.executable} -m pip install -q gdown")
    for ds, (name, gid, onedrive) in DATA.items():
        arc = os.path.join(out, "data", name + ".archive")
        if not os.path.exists(arc):
            _download(ds, gid, onedrive, arc)
        print(f"[prepare] {ds}: {os.path.getsize(arc) / 2**30:.2f} GB", flush=True)
    import torchvision
    torchvision.datasets.CIFAR100(os.path.join(out, "data"), train=True, download=True)
    sh(f"rm -rf {out}/data/cifar-100-python")
    open(os.path.join(out, "READY"), "w").close()
    sh(f"du -sh {out}/*")


def find_assets():
    hits = sorted(glob.glob("/kaggle/input/**/lbr_assets/READY", recursive=True))
    return os.path.dirname(hits[0]) if hits else None


def setup(assets):
    if not os.path.isdir(LBR_DIR):
        shutil.copytree(os.path.join(assets, "LBR"), LBR_DIR, symlinks=True)
    sh(f"{sys.executable} -m pip install -q --no-index --no-deps {assets}/wheels/*")
    hub = os.path.join(TMP, "torch_home", "hub", "checkpoints")
    os.makedirs(hub, exist_ok=True)
    w = os.path.join(hub, os.path.basename(VIT_URL))
    if not os.path.exists(w):
        os.symlink(os.path.join(assets, "weights", os.path.basename(VIT_URL)), w)
    os.environ["TORCH_HOME"] = os.path.join(TMP, "torch_home")
    # timm 0.6.12 does not import on Python >= 3.11 (mutable dataclass default in maxxvit.py)
    import importlib.util
    f = os.path.join(os.path.dirname(importlib.util.find_spec("timm").origin), "models", "maxxvit.py")
    s = open(f).read()
    s2 = (s.replace("from dataclasses import dataclass, replace\n", "from dataclasses import dataclass, replace, field\n")
          .replace("    conv_cfg: MaxxVitConvCfg = MaxxVitConvCfg()\n",
                   "    conv_cfg: MaxxVitConvCfg = field(default_factory=MaxxVitConvCfg)\n")
          .replace("    transformer_cfg: MaxxVitTransformerCfg = MaxxVitTransformerCfg()\n",
                   "    transformer_cfg: MaxxVitTransformerCfg = field(default_factory=MaxxVitTransformerCfg)\n"))
    if s2 != s:
        open(f, "w").write(s2)
    sh(f"{sys.executable} -c \"import timm, torch; print('timm', timm.__version__, 'torch', torch.__version__, "
       f"torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')\"")
    os.makedirs(DATA_DIR, exist_ok=True)
    link = os.path.join(LBR_DIR, "data", "datasets")
    if os.path.islink(link):
        os.remove(link)
    if not os.path.exists(link):
        os.symlink(DATA_DIR, link)


def _find_split_root(top):
    for root, dirs, _ in os.walk(top):
        if "train" in dirs and "test" in dirs:
            return root
    return None


def get_data(ds, assets):
    if ds == "cifar224":
        if not os.path.isdir(os.path.join(DATA_DIR, "cifar-100-python")):
            shutil.copy(os.path.join(assets, "data", "cifar-100-python.tar.gz"), DATA_DIR)
            shutil.unpack_archive(os.path.join(DATA_DIR, "cifar-100-python.tar.gz"), DATA_DIR)
        return
    name = DATA[ds][0]
    target = os.path.join(DATA_DIR, name)
    if os.path.isdir(os.path.join(target, "train")):
        return
    arc = os.path.join(assets, "data", f"{name}.archive")
    out = os.path.join(TMP, f"{name}_x")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    fmt = "zip" if open(arc, "rb").read(2) == b"PK" else "tar"
    shutil.unpack_archive(arc, out, format=fmt)
    root = _find_split_root(out)
    assert root, f"no train/ and test/ inside the {ds} archive"
    os.rename(root, target)
    print(f"[data] {ds}: {len(os.listdir(os.path.join(target, 'train')))} train classes", flush=True)


def restore_logs():
    """Logs (incl. *.resume.pt) of an earlier version attached as input -> continue from the last task."""
    for d in sorted(glob.glob("/kaggle/input/**/LBR/logs", recursive=True)):
        if "lbr_assets" in d:
            continue
        print("[resume] logs from", d, flush=True)
        shutil.copytree(d, os.path.join(LBR_DIR, "logs"), dirs_exist_ok=True)
    for d in sorted(glob.glob("/kaggle/input/**/lbr_results", recursive=True)):
        shutil.copytree(d, os.path.join(WORK, "lbr_results"), dirs_exist_ok=True)


def parse_log(path):
    txt = open(path).read()
    curves = re.findall(r"CNN top1 curve: \[([^\]]*)\]", txt)
    curve = [float(x) for x in curves[-1].split(",")] if curves else []
    return curve


def run(ds, deadline, res_dir, out_dir):
    cfg = CONFIGS[ds]
    res = os.path.join(res_dir, ds + ".json")
    if os.path.exists(res):
        return "done (earlier)"
    left = deadline - time.time()
    if left < 900:
        return "not started (no time left)"
    print(f"[run] {ds}: {cfg}", flush=True)
    t0 = time.time()
    with open(os.path.join(out_dir, ds + ".txt"), "a") as f:
        p = subprocess.Popen([sys.executable, "main.py", "--config", cfg], cwd=LBR_DIR,
                             stdout=f, stderr=subprocess.STDOUT)
        try:
            rc = p.wait(timeout=left)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            return "paused (budget), attach this output and run again to resume"
    if rc != 0:
        return f"FAILED rc={rc}, see lbr_stdout/{ds}.txt"
    c = json.load(open(os.path.join(LBR_DIR, cfg)))
    init = 0 if c["init_cls"] == c["increment"] else c["init_cls"]
    log = (f"{LBR_DIR}/logs/{c['model_name']}/{c['dataset']}/{init}/{c['increment']}/"
           f"{c['prefix']}_{c['seed'][0]}_{c['convnet_type']}.log")
    curve = parse_log(log)
    r = {"dataset": ds, "config": cfg, "curve": curve, "avg": sum(curve) / len(curve), "last": curve[-1],
         "rsiat_paper_avg_last": PAPER[ds], "hours_this_session": (time.time() - t0) / 3600}
    json.dump(r, open(res, "w"), indent=1)
    return f"done Avg {r['avg']:.2f} Last {r['last']:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(CONFIGS))
    ap.add_argument("--budget-hours", type=float, default=11.5)
    ap.add_argument("--prepare", action="store_true")
    a = ap.parse_args()
    os.makedirs(TMP, exist_ok=True)
    if a.prepare:
        return prepare()
    deadline = time.time() + a.budget_hours * 3600
    assets = find_assets()
    assert assets, "attach the output of the lbr-assets notebook as input"
    setup(assets)
    restore_logs()
    res_dir = os.path.join(WORK, "lbr_results")
    out_dir = os.path.join(WORK, "lbr_stdout")
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    status = {}
    for ds in a.datasets:
        get_data(ds, assets)
        status[ds] = run(ds, deadline, res_dir, out_dir)
        print(f"[run] {ds}: {status[ds]}", flush=True)
    print("\n| dataset | LBR Avg | LBR Last | RSIAT paper Avg | RSIAT paper Last |")
    print("|---|---|---|---|---|")
    for f in sorted(glob.glob(os.path.join(res_dir, "*.json"))):
        r = json.load(open(f))
        p = r["rsiat_paper_avg_last"]
        print(f"| {r['dataset']} | {r['avg']:.2f} | {r['last']:.2f} | {p[0]} | {p[1]} |")
    for k, v in status.items():
        print(f"[status] {k}: {v}")


if __name__ == "__main__":
    main()

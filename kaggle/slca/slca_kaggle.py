"""Run the original SLCA++ (Full fine-tuning) on Kaggle.

Two notebooks:
  1. CPU notebook WITH Internet:   %run slca_kaggle.py --prepare
     -> output folder slca_assets/ (SLCA code, timm 0.5.4 wheel, ViT weights, datasets as .tar)
  2. GPU notebook (RTX Pro 6000, Internet off), slca_assets attached as input:
     %run slca_kaggle.py --datasets cub cars --seeds 1993 1996 1997 --parallel 3

Code changes to the official repo (applied to a copy, see patch_slca):
  * config key "full_ft": after SLCApp's hybrid freezing, make every backbone parameter trainable
    again (= SLCA++ Full in the paper: SL + SCE + CA with feature scaling, all 85.8M params, lr 1e-4).
  * keep only the newest checkpoint of each run (disk space); num_workers from SLCA_WORKERS.
Nothing else is changed. Resume: attach the previous GPU version's output as an input as well;
(dataset, seed) pairs that already have a result there are skipped.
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

HERE = os.path.dirname(os.path.abspath(__file__))
SLCA_URL = "https://github.com/GengDavid/SLCA"
SLCA_COMMIT = "169d4e6b91e3ca30caa717200c1944981c4426d1"  # pinned, main on 2026-12-11
WORK = "/kaggle/working"
TMP = "/tmp/slca"
VIT_URL = ("https://storage.googleapis.com/vit_models/augreg/"
           "B_16-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.0-sd_0.0.npz")
MOCO_GDRIVE = "1bshDu4jEKztZZvwpTVXSAuCsDoXwCkfy"  # SLCA README, converted MoCo v3 ViT-B 300ep
MOCO_FB = "https://dl.fbaipublicfiles.com/moco-v3/vit-b-300ep/vit-b-300ep.pth.tar"  # official, converted below
CUB_URLS = ["https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1"]
CARS_HF = "https://huggingface.co/datasets/tanganke/stanford_cars/resolve/main/data/{split}-0000{i}-of-00002.parquet"
# ImageNet-R 24k/6k split used by LAMDA-PILOT (same archive as the RSIAT bundle)
INR_GDRIVE = "1SG4TbiL8_DooekztyCVK8mPmfhMo8fkR"
INR_ONEDRIVE = ("https://entuedu-my.sharepoint.com/:u:/g/personal/n2207876b_e_ntu_edu_sg/"
                "EU4jyLL29CtBsZkB6y-JSbgBzWF5YHhBAUz1Qw8qM2954A?e=hlWpNW")

# dataset key -> (folder that utils/data.py reads under data/, archive in the bundle)
DATA = {"cub": "cub_200", "cars": "cars196", "imagenetr": "imagenet-r"}
ORDER = ["imagenetr", "cars", "cub", "cifar"]  # longest first

# SLCA++ paper (2408.08295), Last-Acc / Inc-Acc, mean over 3 seeds; keys (version, dataset, backbone)
PAPER_HYBRID = {
    ("cub", "in21k"): (86.59, 91.63), ("cars", "in21k"): (73.97, 79.46),
    ("imagenetr", "in21k"): (78.09, 82.95), ("cifar", "in21k"): (91.46, 94.20),
    ("cub", "mocov3"): (75.48, 82.94), ("cars", "mocov3"): (69.71, 75.67),
    ("imagenetr", "mocov3"): (69.01, 74.75), ("cifar", "mocov3"): (84.77, 89.53),
}
PAPER_FULL = {
    ("cub", "in21k"): (86.07, 91.52), ("cars", "in21k"): (72.20, 79.24),
    ("imagenetr", "in21k"): (79.78, 84.31), ("cifar", "in21k"): (91.69, 94.47),
    ("cub", "mocov3"): (74.35, 81.95), ("cars", "mocov3"): (68.04, 74.02),
    ("imagenetr", "mocov3"): (68.84, 73.77), ("cifar", "mocov3"): (85.12, 89.62),
}
PAPER = {**{("full",) + k: v for k, v in PAPER_FULL.items()},
         **{("hybrid",) + k: v for k, v in PAPER_HYBRID.items()}}
JOINT = {("cub", "in21k"): 88.00, ("cars", "in21k"): 80.31, ("imagenetr", "in21k"): 80.76,
         ("cifar", "in21k"): 93.22, ("cub", "mocov3"): 79.55, ("cars", "mocov3"): 74.52,
         ("imagenetr", "mocov3"): 72.80, ("cifar", "mocov3"): 89.11}


def sh(cmd, **kw):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=True, **kw)


# ----------------------------------------------------------------------------- prepare (CPU + Internet)
def prepare(out, skip):
    os.makedirs(f"{out}/data", exist_ok=True)
    os.makedirs(f"{out}/wheels", exist_ok=True)
    os.makedirs(f"{out}/weights", exist_ok=True)
    os.makedirs(TMP, exist_ok=True)
    if not os.path.isdir(f"{out}/SLCA"):
        sh(f"git clone -q {SLCA_URL} {out}/SLCA && cd {out}/SLCA && git checkout -q {SLCA_COMMIT} && rm -rf .git")
    shutil.copytree(HERE, f"{out}/scripts", dirs_exist_ok=True)
    sh(f"{sys.executable} -m pip download -q --no-deps -d {out}/wheels timm==0.5.4")
    w = f"{out}/weights/{os.path.basename(VIT_URL)}"
    if not os.path.exists(w):
        sh(f"wget -q -O {w} {VIT_URL}")
    sh(f"{sys.executable} -m pip install -q gdown pyarrow")
    if "mocov3" not in skip:
        m = f"{out}/weights/mocov3-vit-base-300ep.pth"
        if not os.path.exists(m):
            try:
                sh(f"{sys.executable} -m gdown -q -O {m} https://drive.google.com/uc?id={MOCO_GDRIVE}")
            except subprocess.CalledProcessError:
                print("[prepare] SLCA's MoCo v3 file failed, converting the official MoCo v3 checkpoint")
                import torch
                sh(f"wget -q -O {TMP}/moco.pth.tar {MOCO_FB}")
                sd = torch.load(f"{TMP}/moco.pth.tar", map_location="cpu", weights_only=False)["state_dict"]
                pre = "module.base_encoder."
                sd = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre) and not k[len(pre):].startswith("head")}
                torch.save({"model": sd}, m)
    if "cub" not in skip:
        _prep_cub(out)
    if "cars" not in skip:
        _prep_cars(out)
    if "imagenetr" not in skip:
        _prep_inr(out)
    if "cifar" not in skip:
        import torchvision
        torchvision.datasets.CIFAR100(f"{out}/data", train=True, download=True)
        sh(f"rm -rf {out}/data/cifar-100-python")
    open(f"{out}/READY", "w").close()
    sh(f"du -sh {out}/* {out}/data/* {out}/weights/*")


def _tar(src_parent, name, tar_path):
    sh(f"tar -cf {tar_path} -C {src_parent} {name}")


def _count(root):
    return {s: (len(os.listdir(f"{root}/{s}")), sum(len(f) for _, _, f in os.walk(f"{root}/{s}")))
            for s in ("train", "val")}


def _prep_cub(out):
    """Official CUB-200-2011 split (5994 train / 5794 test), as split_cub.py in the SLCA repo."""
    tar = f"{out}/data/cub_200.tar"
    if os.path.exists(tar):
        return
    tgz = glob.glob("/kaggle/input/**/CUB_200_2011.tgz", recursive=True)
    src = glob.glob("/kaggle/input/**/CUB_200_2011/images", recursive=True)
    if not tgz and not src:
        tgz = [f"{TMP}/CUB_200_2011.tgz"]
        try:
            sh(f"wget -q -O {tgz[0]} '{CUB_URLS[0]}'")
        except subprocess.CalledProcessError:
            raise SystemExit("CUB download failed: add a Kaggle dataset that contains CUB_200_2011.tgz "
                             "or the CUB_200_2011/ folder (images/, images.txt, train_test_split.txt) "
                             "as an input of this notebook and run again")
    if tgz:
        sh(f"tar -xzf {tgz[0]} -C {TMP}")
        src = [f"{TMP}/CUB_200_2011/images"]
    base = os.path.dirname(src[0])
    ids = dict(l.split() for l in open(f"{base}/images.txt"))
    split = dict(l.split() for l in open(f"{base}/train_test_split.txt"))
    dst = f"{TMP}/cub_200"
    for i, rel in ids.items():
        sub = "train" if split[i] == "1" else "val"
        d = os.path.join(dst, sub, os.path.dirname(rel))
        os.makedirs(d, exist_ok=True)
        shutil.copy(os.path.join(src[0], rel), d)
    print("[prepare] cub:", _count(dst))
    _tar(TMP, "cub_200", tar)
    shutil.rmtree(dst)


def _prep_cars(out):
    """Stanford Cars official split (8144 train / 8041 test) from the HF parquet mirror.
    Class folders are named by the official class index (000..195) so sorting keeps that order."""
    tar = f"{out}/data/cars196.tar"
    if os.path.exists(tar):
        return
    import pyarrow.parquet as pq
    dst = f"{TMP}/cars196"
    for split, sub in (("train", "train"), ("test", "val")):
        n = 0
        for i in range(2):
            p = f"{TMP}/cars_{split}_{i}.parquet"
            if not os.path.exists(p):
                sh(f"wget -q -O {p} {CARS_HF.format(split=split, i=i)}")
            t = pq.read_table(p).to_pydict()
            for img, lab in zip(t["image"], t["label"]):
                d = f"{dst}/{sub}/{lab:03d}"
                os.makedirs(d, exist_ok=True)
                b = img["bytes"]
                ext = ".png" if b[:4] == b"\x89PNG" else ".jpg"
                with open(f"{d}/{n:05d}{ext}", "wb") as f:
                    f.write(b)
                n += 1
            os.remove(p)
    print("[prepare] cars:", _count(dst))
    _tar(TMP, "cars196", tar)
    shutil.rmtree(dst)


def _prep_inr(out):
    tar = f"{out}/data/imagenet-r.tar"
    if os.path.exists(tar):
        return
    arc = f"{TMP}/imagenet-r.archive"
    old = glob.glob("/kaggle/input/**/data/imagenet-r.archive", recursive=True)  # RSIAT/LBR bundle
    if old:
        arc = old[0]
    elif not os.path.exists(arc):
        try:
            sh(f"{sys.executable} -m gdown --fuzzy -O {arc} https://drive.google.com/file/d/{INR_GDRIVE}/view")
        except subprocess.CalledProcessError:
            sh(f"wget -q -O {arc} '{INR_ONEDRIVE}&download=1'")
    x = f"{TMP}/inr_x"
    shutil.rmtree(x, ignore_errors=True)
    os.makedirs(x)
    fmt = "zip" if open(arc, "rb").read(2) == b"PK" else "tar"
    shutil.unpack_archive(arc, x, format=fmt)
    root = next(r for r, d, _ in os.walk(x) if "train" in d and "test" in d)
    os.rename(f"{root}/test", f"{root}/val")
    os.rename(root, f"{TMP}/imagenet-r")
    print("[prepare] imagenet-r:", _count(f"{TMP}/imagenet-r"))
    _tar(TMP, "imagenet-r", tar)
    shutil.rmtree(f"{TMP}/imagenet-r")
    shutil.rmtree(x, ignore_errors=True)


# ----------------------------------------------------------------------------- GPU side
def find_assets():
    hits = sorted(glob.glob("/kaggle/input/**/slca_assets/READY", recursive=True))
    return os.path.dirname(hits[0]) if hits else None


def patch_slca(d):
    def sub(path, old, new):
        p = os.path.join(d, path)
        s = open(p).read()
        if new in s:
            return
        assert old in s, f"patch target not found in {path}"
        open(p, "w").write(s.replace(old, new, 1))

    # SLCA++ Full: undo the hybrid-SL freezing when the config says full_ft
    sub("models/slca_pp.py", "        # reset global values according to args\n",
        "        if args.get('full_ft', False):  # [kaggle patch] SLCA++ Full\n"
        "            for p in self._network.convnet.parameters():\n"
        "                p.requires_grad = True\n"
        "            logging.info('full_ft: trainable backbone params {}'.format(\n"
        "                sum(p.numel() for p in self._network.convnet.parameters())))\n"
        "        # reset global values according to args\n")
    # keep only the newest checkpoint of a run
    sub("models/base.py", "        torch.save(save_dict, '{}_{}.pth'.format(filename, self._cur_task))\n",
        "        torch.save(save_dict, '{}_{}.pth'.format(filename, self._cur_task))\n"
        "        import os as _os  # [kaggle patch] keep only the newest checkpoint\n"
        "        _old = '{}_{}.pth'.format(filename, self._cur_task - 1)\n"
        "        if _os.path.exists(_old):\n"
        "            _os.remove(_old)\n")
    # TF32 matmuls (RTX Pro 6000): ~3x faster fp32 training, tiny numeric change
    sub("main.py", "from evaluator import test\n",
        "from evaluator import test\nimport torch  # [kaggle patch] TF32\n"
        "torch.backends.cuda.matmul.allow_tf32 = True\ntorch.backends.cudnn.allow_tf32 = True\n")
    # SLCA++ + LBR learner (x' replay), selected by model_name containing "slcalbr"
    shutil.copy(os.path.join(HERE, "slca_lbr.py"), os.path.join(d, "models", "slca_lbr.py"))
    sub("utils/factory.py", "    if 'slcapp' in name:\n",
        "    if 'slcalbr' in name:  # [kaggle patch]\n        from models.slca_lbr import SLCALBR\n"
        "        return SLCALBR(args)\n    if 'slcapp' in name:\n")
    for f in ("models/slca_pp.py", "models/slca.py"):
        sub(f, "num_workers = 8\n", "num_workers = int(__import__('os').environ.get('SLCA_WORKERS', 8))\n")


def setup(assets, slca_dir):
    if not os.path.isdir(slca_dir):
        shutil.copytree(f"{assets}/SLCA", slca_dir)
    patch_slca(slca_dir)
    for f in glob.glob(f"{HERE}/configs/*.json"):
        os.makedirs(f"{slca_dir}/exps/kaggle", exist_ok=True)
        shutil.copy(f, f"{slca_dir}/exps/kaggle/")
    sh(f"{sys.executable} -m pip install -q --no-index --no-deps {assets}/wheels/timm-0.5.4*.whl")
    hub = f"{TMP}/torch_home/hub/checkpoints"
    os.makedirs(hub, exist_ok=True)
    w = f"{hub}/{os.path.basename(VIT_URL)}"
    if not os.path.exists(w):
        os.symlink(f"{assets}/weights/{os.path.basename(VIT_URL)}", w)
    os.environ["TORCH_HOME"] = f"{TMP}/torch_home"
    moco = f"{assets}/weights/mocov3-vit-base-300ep.pth"
    if os.path.exists(moco) and not os.path.exists(f"{slca_dir}/mocov3-vit-base-300ep.pth"):
        os.symlink(moco, f"{slca_dir}/mocov3-vit-base-300ep.pth")
    os.makedirs(f"{TMP}/data", exist_ok=True)
    if not os.path.lexists(f"{slca_dir}/data"):
        os.symlink(f"{TMP}/data", f"{slca_dir}/data")
    sh(f"{sys.executable} -c \"import timm, torch; print('timm', timm.__version__, 'torch', torch.__version__, "
       f"torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')\"")


def get_data(ds, assets):
    if ds == "cifar":
        if not os.path.isdir(f"{TMP}/data/cifar-100-python"):
            shutil.unpack_archive(f"{assets}/data/cifar-100-python.tar.gz", f"{TMP}/data")
        return
    name = DATA[ds]
    if not os.path.isdir(f"{TMP}/data/{name}/train"):
        sh(f"tar -xf {assets}/data/{name}.tar -C {TMP}/data")
    print(f"[data] {ds}:", _count(f"{TMP}/data/{name}"), flush=True)


def parse_log(path):
    curve = None
    for line in open(path, errors="ignore"):
        m = re.search(r"CNN top1 curve: \[(.*)\]", line)
        if m:
            body = re.sub(r"np\.float\d*\(([^)]*)\)", r"\1", m.group(1))  # numpy 2 repr
            curve = [float(x) for x in body.split(",")]
    return curve


def parse_heads(path):
    """[HEADS] curve <name>: [..] lines of slca_lbr.py (v3) -> {name: curve}."""
    out = {}
    for line in open(path, errors="ignore"):
        m = re.search(r"\[HEADS\] curve (\S+): \[(.*)\]", line)
        if m:
            out[m.group(1)] = [float(x) for x in m.group(2).split(",")]
    return out


def parse_drift_age(path):
    """[DRIFTAGE] task t key ages [..] mean [..] cov [..] lines of slca_lbr.py (v10) -> list of dicts."""
    out = []
    for line in open(path, errors="ignore"):
        m = re.search(r"\[DRIFTAGE\] task (\d+) (\S+) ages \[(.*?)\] mean \[(.*?)\] cov \[(.*?)\]", line)
        if m:
            f = lambda g: [float(x) for x in g.split(",") if x.strip()]
            out.append(dict(task=int(m.group(1)), key=m.group(2), ages=[int(a) for a in f(m.group(3))],
                            mean=f(m.group(4)), cov=f(m.group(5))))
    return out


def parse_mlp_drift(path):
    """[MLPDRIFT] lines of slca_lbr.py (v11), text after the tag."""
    return [l.split("[MLPDRIFT] ", 1)[1].strip() for l in open(path, errors="ignore") if "[MLPDRIFT] " in l]


def mlp_drift_lines(rows):
    lines = []
    for k in sorted(rows):
        cum = [l for l in rows[k].get("mlp_drift") or [] if " cum " in l]
        if cum:
            lines += ["", f"Drift through the last MLP, {' '.join(map(str, k))}, last task: {cum[-1]}"]
    return lines


def drift_age_lines(rows):
    """Per (version, dataset, backbone) and stored-stats key: errors by class age, mean over seeds,
    after the final task and averaged over all tasks."""
    import statistics as st
    lines = []
    for vdb in sorted({k[:3] for k in rows if rows[k].get("drift_age")}):
        rs = [rows[k] for k in sorted(rows) if k[:3] == vdb and rows[k].get("drift_age")]
        # a run whose measurement stopped early would mix different "final" tasks
        rs = [r for r in rs if max(e["task"] for e in r["drift_age"]) == len(r["curve"]) - 1]
        if not rs:
            continue
        lines += ["", f"Drift error by class age, {' '.join(map(str, vdb))} ({len(rs)} seeds). "
                  "mean = |mu_hat - mu| / sqrt(tr Sigma) x100, cov = |Sigma_hat - Sigma|_F / |Sigma|_F x100.", "",
                  "| key | when | ages | mean | cov |", "|---|---|---|---|---|"]
        keys = sorted({e["key"] for r in rs for e in r["drift_age"]})
        for k in keys:
            for when in ("final", "all"):
                acc = {}
                for r in rs:
                    es = [e for e in r["drift_age"] if e["key"] == k]
                    if not es:
                        continue
                    if when == "final":
                        tmax = max(e["task"] for e in es)
                        es = [e for e in es if e["task"] == tmax]
                    per = {}
                    for e in es:
                        for a, mv, cv in zip(e["ages"], e["mean"], e["cov"]):
                            per.setdefault(a, []).append((mv, cv))
                    for a, v in per.items():
                        acc.setdefault(a, []).append((st.mean(x[0] for x in v), st.mean(x[1] for x in v)))
                ages = sorted(acc)
                mv = [round(st.mean(x[0] for x in acc[a]), 1) for a in ages]
                cv = [round(st.mean(x[1] for x in acc[a]), 1) for a in ages]
                lines.append(f"| {k} | {when} | {ages} | {mv} | {cv} |")
    return lines


def summarize(res_dirs, out_md):
    rows = {}
    for d in res_dirs:
        for f in glob.glob(f"{d}/*.json"):
            r = json.load(open(f))
            if not isinstance(r, dict) or "curve" not in r:
                continue
            rows[(r.get("version", "full"), r["dataset"], r["backbone"], r["seed"])] = r
    lines = ["| version | dataset | backbone | seeds | Last (ours) | Avg (ours) | Last (paper) | Avg (paper) | Joint |",
             "|---|---|---|---|---|---|---|---|---|"]
    import statistics as st
    for ver, ds, bb in sorted({k[:3] for k in rows}):
        rs = [rows[k] for k in sorted(rows) if k[:3] == (ver, ds, bb)]
        last = [r["curve"][-1] for r in rs]
        avg = [sum(r["curve"]) / len(r["curve"]) for r in rs]
        fmt = lambda v: f"{st.mean(v):.2f}" + (f" ± {st.stdev(v):.2f}" if len(v) > 1 else "")
        p = PAPER.get((ver, ds, bb), ("-", "-"))
        lines.append(f"| {ver} | {ds} | {bb} | {','.join(str(r['seed']) for r in rs)} | {fmt(last)} | {fmt(avg)} "
                     f"| {p[0]} | {p[1]} | {JOINT.get((ds, bb), '-')} |")
    lines.append("")
    hk = sorted({k[:3] for k in rows if rows[k].get("heads")})
    if hk:  # v3: several heads on the same backbone
        lines += ["Heads on the same backbone (Last / Avg, mean ± std over seeds):", "",
                  "| version | dataset | backbone | head | seeds | Last | Avg |", "|---|---|---|---|---|---|---|"]
        for ver, ds, bb in hk:
            rs = [rows[k] for k in sorted(rows) if k[:3] == (ver, ds, bb) and rows[k].get("heads")]
            for h in sorted(rs[0]["heads"]):
                cs = [r["heads"][h] for r in rs if len(r["heads"].get(h, [])) == len(r["curve"])
                      and all(x == x for x in r["heads"][h])]  # complete curves without nan (failed head)
                if not cs:
                    continue
                last = [c[-1] for c in cs]
                avg = [sum(c) / len(c) for c in cs]
                lines.append(f"| {ver} | {ds} | {bb} | {h} | {len(cs)}/{len(rs)} | {fmt(last)} | {fmt(avg)} |")
        lines.append("")
    lines += drift_age_lines(rows)
    lines += mlp_drift_lines(rows)
    lines.append("")
    for k in sorted(rows):
        lines.append(f"- {k[0]} {k[1]} {k[2]} seed {k[3]}: curve {rows[k]['curve']}  ({rows[k]['hours']:.2f} h)")
    txt = "\n".join(lines)
    open(out_md, "w").write(txt + "\n")
    print("\n" + txt, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true", help="build the offline bundle (CPU notebook, Internet on)")
    ap.add_argument("--skip", nargs="*", default=[], help="--prepare: parts to leave out")
    ap.add_argument("--datasets", nargs="+", default=["cub", "cars"], choices=ORDER)
    ap.add_argument("--backbone", nargs="+", default=["in21k"], choices=["in21k", "mocov3"])
    ap.add_argument("--version", nargs="+", default=["full"], choices=["full", "hybrid", "lbr"],
                    help="full = SLCA++ Full (configs/), hybrid = SLCA++ LoRA (official exps/slcapp), "
                         "lbr = SLCA++ Full + x' replay (slca_lbr.py)")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value (value parsed as JSON)")
    ap.add_argument("--tag", default="", help="suffix for result names, e.g. xp or xpdrift")
    ap.add_argument("--make-code", action="store_true", help="copy this folder to /kaggle/working/slca_code")
    ap.add_argument("--seeds", nargs="+", type=int, default=[1993, 1996, 1997])
    ap.add_argument("--parallel", type=int, default=3, help="runs at once on the GPU")
    ap.add_argument("--budget-hours", type=float, default=11.3)
    ap.add_argument("--keep-ckpt", action="store_true", help="keep the final checkpoint of each run (~350 MB)")
    ap.add_argument("--echo", action="store_true", help="print the per-task head and drift lines to the notebook log")
    a = ap.parse_args()
    if a.prepare:
        return prepare(f"{WORK}/slca_assets", set(a.skip))
    if a.make_code:
        shutil.copytree(HERE, f"{WORK}/slca_code", dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__"))
        return print("[code] ->", f"{WORK}/slca_code", sorted(os.listdir(f"{WORK}/slca_code")))

    t0 = time.time()
    deadline = t0 + a.budget_hours * 3600
    run_hours = []  # finished run times, so a run that cannot finish before the deadline is not started
    assets = find_assets()
    assert assets, "slca_assets not found: attach the output of the --prepare notebook as an input"
    os.makedirs(TMP, exist_ok=True)
    slca_dir = f"{TMP}/SLCA"
    setup(assets, slca_dir)
    jobs = [(v, b, d, s) for v in a.version for b in a.backbone
            for d in sorted(a.datasets, key=ORDER.index) for s in a.seeds]
    for d in dict.fromkeys(j[2] for j in jobs):
        get_data(d, assets)

    res_dir, out_dir, ck_dir = f"{WORK}/results", f"{WORK}/stdout", f"{WORK}/ckpt"
    for x in (res_dir, out_dir, ck_dir):
        os.makedirs(x, exist_ok=True)
    for f in glob.glob("/kaggle/input/**/results/*.json", recursive=True):  # resume: carry old results over
        try:
            ok = "curve" in json.load(open(f)) and os.path.basename(f).startswith(("full", "hybrid", "lbr"))
        except Exception:
            ok = False
        if ok and not os.path.exists(f"{res_dir}/{os.path.basename(f)}"):
            shutil.copy(f, res_dir)
    workers = max(4, min(16, (os.cpu_count() or 8) // max(1, a.parallel) - 2))
    lock, queue, status = threading.Lock(), list(jobs), {}

    def worker():
        while True:
            with lock:
                if not queue:
                    return
                ver, bb, ds, seed = queue.pop(0)
            tag = f"{ver}{'-' + a.tag if a.tag else ''}_{ds}_{bb}_s{seed}"
            if os.path.exists(f"{res_dir}/{tag}.json"):
                status[tag] = "done (earlier)"
                continue
            need = max([1800] + [1.15 * h * 3600 for h in run_hours])
            if deadline - time.time() < need:
                status[tag] = f"not started (no time left, need {need / 3600:.1f} h)"
                continue
            if ver in ("full", "lbr"):
                cfg = json.load(open(f"{slca_dir}/exps/kaggle/slcapp_full_{ds}_{bb}.json"))
                if ver == "lbr":
                    cfg["model_name"] = cfg["model_name"].replace("slcapp_", "slcalbr_") + (f"_{a.tag}" if a.tag else "")
            else:
                name = {"imagenetr": "imgnetr"}.get(ds, ds)
                cfg = json.load(open(f"{slca_dir}/exps/slcapp/slcapp_{name}_lora{'_mocov3' if bb == 'mocov3' else ''}.json"))
                cfg["device"] = ["0"]
            for kv in a.set:
                k, v = kv.split("=", 1)
                try:
                    cfg[k] = json.loads(v)
                except json.JSONDecodeError:
                    cfg[k] = v
            if int(cfg.get("lora_rank", 0)) > 0 and "lora" not in cfg["convnet_type"]:  # LoRA backbone
                cfg["convnet_type"] = cfg["convnet_type"].replace("vit-b-p16", "vit-b-p16-lora", 1)
                cfg["full_ft"] = False
            cfg["seed"] = [seed]
            cfg["prefix"] = f"kaggle_s{seed}"
            cfg_path = f"{slca_dir}/exps/kaggle/run_{tag}.json"
            json.dump(cfg, open(cfg_path, "w"), indent=2)
            os.makedirs(f"{slca_dir}/logs", exist_ok=True)
            log = f"{out_dir}/{tag}.txt"
            print(f"[run] start {tag} ({workers} data workers)", flush=True)
            t1 = time.time()
            env = dict(os.environ, SLCA_WORKERS=str(workers), PYTHONUNBUFFERED="1")
            with open(log, "w") as f:  # per-task numbers are echoed: the notebook log survives a stopped session
                p = subprocess.Popen([sys.executable, "main.py", "--config", cfg_path], cwd=slca_dir, text=True,
                                     errors="ignore", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
                for line in p.stdout:
                    f.write(line)
                    f.flush()
                    if a.echo and re.search(r"\[DRIFTAGE\]|\[MLPDRIFT\]|\[DIAG\] CA |Learning on|\[HEADS\] (task \d+: |failed|task \d+ abl/\S+ failed)|top1 curve", line):
                        print(f"[{tag}] {line.split('=> ', 1)[-1].strip()[:4000]}", flush=True)
                rc = p.wait()
            curve = parse_log(log)
            run_hours.append((time.time() - t1) / 3600)
            if rc == 0 and curve and len(curve) >= 10:
                diag = [l.split("[DIAG] ", 1)[1].strip() for l in open(log, errors="ignore") if "[DIAG] " in l]
                json.dump({"version": ver + (f"-{a.tag}" if a.tag else ""), "dataset": ds, "backbone": bb,
                           "seed": seed, "curve": curve, "diag": diag, "set": a.set, "heads": parse_heads(log),
                           "drift_age": parse_drift_age(log), "mlp_drift": parse_mlp_drift(log),
                           "hours": (time.time() - t1) / 3600}, open(f"{res_dir}/{tag}.json", "w"))
                status[tag] = f"done: Last {curve[-1]:.2f}, Avg {sum(curve) / len(curve):.2f}"
                for l in diag:
                    print(f"[diag] {tag}: {l}", flush=True)
                if a.keep_ckpt:
                    for c in glob.glob(f"{slca_dir}/logs/{cfg['model_name']}_{cfg['model_postfix']}/kaggle_s{seed}_*.pth"):
                        shutil.move(c, f"{ck_dir}/{tag}_{os.path.basename(c)}")
            else:
                status[tag] = f"FAILED rc={rc}, see stdout/{tag}.txt"
            for c in glob.glob(f"{slca_dir}/logs/{cfg['model_name']}_{cfg['model_postfix']}/kaggle_s{seed}_*.pth"):
                os.remove(c)
            print(f"[run] {tag}: {status[tag]} ({(time.time() - t1) / 3600:.2f} h)", flush=True)

    threads = [threading.Thread(target=worker) for _ in range(max(1, a.parallel))]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        time.sleep(600)
        print(f"[alive] {(time.time() - t0) / 3600:.2f} h, status so far: {status}", flush=True)
    print("\n[status]", json.dumps(status, indent=1))
    summarize([res_dir], f"{WORK}/slca_results.md")
    print(f"[total] {(time.time() - t0) / 3600:.2f} h")


if __name__ == "__main__":
    main()

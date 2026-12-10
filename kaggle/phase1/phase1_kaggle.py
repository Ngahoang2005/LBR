"""Giai doan 1: chay LBR 4b co diag_dump tren IN-A, CUB, IN-R (song song tren 1 GPU) cho mot seed, roi chay
diag_phase1_offline.py tren dump cua moi tap ngay khi tap do xong.

Notebook GPU (Internet tat), input gan vao:
  - output cua notebook assets (thu muc lbr_assets/ hoac rsiat_assets/: data, wheels, weights), va
  - output cua notebook code (thu muc lbr_code/LBR, tao bang --make-code o notebook co Internet), hoac lbr_assets moi.
Cell:
  import glob
  D = [p for p in glob.glob('/kaggle/input/**/LBR/kaggle/phase1/phase1_kaggle.py', recursive=True) if 'lbr_code' in p][0]
  %run $D --seed 1993
Notebook code (Internet bat, khong can GPU):
  !git clone -q -b claude/project-thread-erbz3s https://github.com/Ngahoang2005/LBR /tmp/LBR
  %run /tmp/LBR/kaggle/phase1/phase1_kaggle.py --make-code
Ket qua: /kaggle/working/p1_results/<tap>_s<seed>.json (+ .txt), log o /kaggle/working/LBR/logs, dump task cuoi o
/kaggle/working/p1_dump/<prefix>/taskXX.pt (dump fp16 moi task), checkpoint nhe moi task va _final.pt trong logs.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "kaggle", "lbr_best"))
import lbr_kaggle as K  # noqa: E402

WORK = "/kaggle/working"
DUMP = "/tmp/lbr/dump"
DATASETS = ["imageneta", "cub", "imagenetr"]


def make_code(out=os.path.join(WORK, "lbr_code")):
    shutil.copytree(REPO, os.path.join(out, "LBR"), dirs_exist_ok=True, symlinks=True,
                    ignore=shutil.ignore_patterns(".git", "logs", "images", "report"))
    open(os.path.join(out, "READY"), "w").close()
    K.sh(f"du -sh {out}")


def find_assets():
    for pat in ("/kaggle/input/**/lbr_assets/READY", "/kaggle/input/**/rsiat_assets/READY"):
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return os.path.dirname(hits[0])
    return None


VARIANTS = {"4b": {}, "caf": {"lbr_ca": "f"}, "raefix": {"rae_fix": True}, "rsiat": {}}
# LBR-MoE (block cuoi = MoE, 1 expert/task): moe_none = router chi du lieu moi (hang cu dong bang, kieu SEMA);
# moe_kl = KL giu routing cu tren x' gia tai router (kieu StaR-MoE); moe_ce = CE qua router -> expert -> f (de xuat);
# moe_real = nhu ce voi x' that lop cu (oracle); moe_cepl = moe_ce + expert cu hoc lr x0.1
for _r in ("none", "kl", "ce", "real"):
    VARIANTS["moe_" + _r] = {"lbr_moe": True, "moe_router": _r}
VARIANTS["moe_cepl"] = {"lbr_moe": True, "moe_router": "ce", "moe_old_lr": 0.1}
# v2: expert moi khoi tao 0, scale adapter khoi cuoi 1.0, anh task t chi qua expert t khi train (expert chuyen biet)
for _r in ("ce", "real", "kl"):
    VARIANTS["moe2_" + _r] = {"lbr_moe": True, "moe_router": _r, "moe_init": "zero", "adapter_scale_last": "1.0",
                              "moe_train_route": "hard"}
# rsiat = RSIAT goc (config exps/adapter_*.json cua repo), dung cung torch_seed=seed nhu cac run LBR
RSIAT_CFG = {"omnibenchmark": "exps/adapter_omnibench.json"}


def write_config(ds, seed, variant="4b", dump=True, extra=None, xtag=""):
    if variant == "rsiat":
        c = json.load(open(os.path.join(REPO, RSIAT_CFG.get(ds, f"exps/adapter_{ds}.json"))))
        dump = False
    else:
        c = json.load(open(os.path.join(REPO, K.CONFIGS[ds])))
    tag = ("" if variant == "4b" else variant + "_") + xtag
    c.update(extra or {})
    c.update(prefix=f"p1_{tag}{ds}_s{seed}", seed=[seed], torch_seed=seed, diag_dump=dump, diag_dir=DUMP,
             keep_task_ckpt=True, **VARIANTS[variant])
    os.makedirs(os.path.join(K.LBR_DIR, "exps", "phase1"), exist_ok=True)
    rel = f"exps/phase1/{c['prefix']}.json"
    json.dump(c, open(os.path.join(K.LBR_DIR, rel), "w"), indent=1)
    return rel, c


def du(path):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs) / 2 ** 30


def trim_output(limit=18.5):
    """Kaggle giu toi da ~20 GB output: neu vuot, xoa dump nen cua cac task som (giu task cuoi moi tap)."""
    size = du(WORK)
    print(f"[output] {size:.1f} GB trong /kaggle/working", flush=True)
    if size <= limit:
        return
    keep = {sorted(glob.glob(d + "/task*.pt"))[-1] for d in glob.glob(os.path.join(WORK, "p1_dump", "*"))
            if glob.glob(d + "/task*.pt")}
    for f in sorted(glob.glob(os.path.join(WORK, "p1_dump", "*", "task*.pt")), key=lambda f: os.path.basename(f)):
        if f in keep:
            continue
        size -= os.path.getsize(f) / 2 ** 30
        os.remove(f)
        print("[output] xoa", f, flush=True)
        if size <= limit:
            return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--make-code", action="store_true")
    ap.add_argument("--budget-hours", type=float, default=11.0)
    ap.add_argument("--no-keep-dump", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], help="ghi de config: key=value (json), vd lr_mult_last=10")
    ap.add_argument("--variant", nargs="+", default=["4b"], choices=list(VARIANTS),
                    help="4b = LBR tot nhat; caf = CA bang Gauss o f; raefix = RAE bo Sigmoid, khoi tao dong nhat; rsiat = RSIAT goc (tu dong --no-dump)")
    ap.add_argument("--no-dump", action="store_true", help="khong diag_dump / khong chay offline (chi run day du)")
    a = ap.parse_args()
    if a.make_code:
        return make_code()
    assert a.seed is not None, "--seed"
    if "rsiat" in a.variant:
        a.no_dump = True
    extra = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            extra[k] = json.loads(v)
        except ValueError:
            extra[k] = v
    xtag = "".join(f"{k}{v}_" for k, v in extra.items()).replace("lr_mult_last", "lm")
    deadline = time.time() + a.budget_hours * 3600
    assets = find_assets()
    assert assets, "gan output cua notebook assets (lbr_assets/ hoac rsiat_assets/) lam input"
    # code: ban LBR chua file nay (lbr_code hoac lbr_assets moi), khong lay LBR cu trong assets
    if not os.path.isdir(K.LBR_DIR):
        shutil.copytree(REPO, K.LBR_DIR, symlinks=True, ignore=shutil.ignore_patterns("logs"))
    K.setup(assets)
    K.restore_logs()
    res_dir, out_dir = os.path.join(WORK, "p1_results"), os.path.join(WORK, "p1_stdout")
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    K.sh("df -h /tmp /kaggle/working | cat; nvidia-smi --query-gpu=name,memory.total --format=csv")
    train, offl, status = {}, {}, {}
    for var, ds in [(v, d) for d in a.datasets for v in a.variant]:
        key = ("" if var == "4b" else var + "_") + xtag + f"{ds}_s{a.seed}"
        if os.path.exists(os.path.join(res_dir, f"{key}_run.json")) and (a.no_dump or os.path.exists(
                os.path.join(res_dir, f"{key}.json"))):
            status[ds] = "done (earlier)"
            continue
        K.get_data(ds, assets)
        rel, c = write_config(ds, a.seed, var, not a.no_dump, extra, xtag)
        f = open(os.path.join(out_dir, f"{key}_train.txt"), "a")
        train[key] = (subprocess.Popen([sys.executable, "main.py", "--config", rel], cwd=K.LBR_DIR, stdout=f,
                                      stderr=subprocess.STDOUT), c, time.time())
        print(f"[train] {key} started", flush=True)
    while train or offl:
        time.sleep(30)
        if time.time() > deadline:
            for p, *_ in list(train.values()) + list(offl.values()):
                p.kill()
            print("[budget] het gio, da dung; gan output nay lam input va chay lai de tiep tuc", flush=True)
            break
        for ds, (p, c, t0) in list(train.items()):
            rc = p.poll()
            if rc is None:
                continue
            del train[ds]
            if rc != 0:
                status[ds] = f"TRAIN FAILED rc={rc}, xem p1_stdout/{ds}_train.txt"
                print("[train]", ds, status[ds], flush=True)
                continue
            init = 0 if c["init_cls"] == c["increment"] else c["init_cls"]
            log = (f"{K.LBR_DIR}/logs/{c['model_name']}/{c['dataset']}/{init}/{c['increment']}/"
                   f"{c['prefix']}_{a.seed}_{c['convnet_type']}.log")
            curve = K.parse_log(log)
            moe = [l.strip() for l in open(log) if "[MOE]" in l] if os.path.exists(log) else []
            json.dump({"run": ds, "variant": c["prefix"], "extra": extra, "seed": a.seed, "curve": curve, "avg": sum(curve) / len(curve),
                       "last": curve[-1], "train_hours": (time.time() - t0) / 3600, "moe": moe},
                      open(os.path.join(res_dir, f"{ds}_run.json"), "w"), indent=1)
            print(f"[train] {ds}: Avg {sum(curve) / len(curve):.2f} Last {curve[-1]:.2f}", flush=True)
            if a.no_dump:
                status[ds] = "done"
                continue
            dump = os.path.join(DUMP, c["prefix"])
            f = open(os.path.join(res_dir, f"{ds}.txt"), "w")
            cmd = [sys.executable, "diag_phase1_offline.py", dump, os.path.join(res_dir, f"{ds}.json")]
            if not a.no_keep_dump:
                cmd += ["--compress-to", os.path.join(WORK, "p1_dump", os.path.basename(dump))]
            offl[ds] = (subprocess.Popen(cmd, cwd=K.LBR_DIR,
                                         stdout=f, stderr=subprocess.STDOUT), dump, time.time())
        for ds, (p, dump, t0) in list(offl.items()):
            rc = p.poll()
            if rc is None:
                continue
            del offl[ds]
            status[ds] = "done" if rc == 0 else f"OFFLINE FAILED rc={rc}, xem p1_results/{ds}.txt"
            print(f"[offline] {ds}: {status[ds]} ({(time.time() - t0) / 60:.0f} phut)", flush=True)
            shutil.rmtree(dump, ignore_errors=True)
    trim_output()
    for ds, s in status.items():
        print(f"[status] {ds}: {s}")
    for f in sorted(glob.glob(os.path.join(res_dir, "*.txt"))):
        print("\n=====", os.path.basename(f))
        print("".join(open(f).readlines()[-20:]))


if __name__ == "__main__":
    main()

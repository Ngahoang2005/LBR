"""Giai doan 1: chay LBR 4b co diag_dump tren IN-A, CUB, IN-R (song song tren 1 GPU) cho mot seed, roi chay
diag_phase1_offline.py tren dump cua moi tap ngay khi tap do xong.

Notebook GPU (Internet tat), input gan vao:
  - output cua notebook assets (thu muc lbr_assets/ hoac rsiat_assets/: data, wheels, weights), va
  - output cua notebook code (thu muc lbr_code/LBR, tao bang --make-code o notebook co Internet), hoac lbr_assets moi.
Cell:
  import glob
  D = glob.glob('/kaggle/input/**/LBR/kaggle/phase1/phase1_kaggle.py', recursive=True)[0]
  %run $D --seed 1993
Notebook code (Internet bat, khong can GPU):
  !git clone -q -b claude/project-thread-erbz3s https://github.com/Ngahoang2005/LBR /tmp/LBR
  %run /tmp/LBR/kaggle/phase1/phase1_kaggle.py --make-code
Ket qua: /kaggle/working/p1_results/<tap>_s<seed>.json (+ .txt), log o /kaggle/working/LBR/logs, dump task cuoi o
/kaggle/working/p1_dump_last/ (de thu them offline sau).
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


def write_config(ds, seed):
    c = json.load(open(os.path.join(REPO, K.CONFIGS[ds])))
    c.update(prefix=f"p1_{ds}_s{seed}", seed=[seed], torch_seed=seed, diag_dump=True, diag_dir=DUMP)
    os.makedirs(os.path.join(K.LBR_DIR, "exps", "phase1"), exist_ok=True)
    rel = f"exps/phase1/p1_{ds}_s{seed}.json"
    json.dump(c, open(os.path.join(K.LBR_DIR, rel), "w"), indent=1)
    return rel, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--make-code", action="store_true")
    ap.add_argument("--budget-hours", type=float, default=11.0)
    ap.add_argument("--no-keep-dump", action="store_true")
    a = ap.parse_args()
    if a.make_code:
        return make_code()
    assert a.seed is not None, "--seed"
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
    for ds in a.datasets:
        if os.path.exists(os.path.join(res_dir, f"{ds}_s{a.seed}.json")):
            status[ds] = "done (earlier)"
            continue
        K.get_data(ds, assets)
        rel, c = write_config(ds, a.seed)
        f = open(os.path.join(out_dir, f"{ds}_s{a.seed}_train.txt"), "a")
        train[ds] = (subprocess.Popen([sys.executable, "main.py", "--config", rel], cwd=K.LBR_DIR, stdout=f,
                                      stderr=subprocess.STDOUT), c, time.time())
        print(f"[train] {ds} seed {a.seed} started", flush=True)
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
                status[ds] = f"TRAIN FAILED rc={rc}, xem p1_stdout/{ds}_s{a.seed}_train.txt"
                print("[train]", ds, status[ds], flush=True)
                continue
            init = 0 if c["init_cls"] == c["increment"] else c["init_cls"]
            log = (f"{K.LBR_DIR}/logs/{c['model_name']}/{c['dataset']}/{init}/{c['increment']}/"
                   f"{c['prefix']}_{a.seed}_{c['convnet_type']}.log")
            curve = K.parse_log(log)
            json.dump({"dataset": ds, "seed": a.seed, "curve": curve, "avg": sum(curve) / len(curve),
                       "last": curve[-1], "train_hours": (time.time() - t0) / 3600},
                      open(os.path.join(res_dir, f"{ds}_s{a.seed}_run.json"), "w"), indent=1)
            print(f"[train] {ds}: Avg {sum(curve) / len(curve):.2f} Last {curve[-1]:.2f}", flush=True)
            dump = os.path.join(DUMP, c["prefix"])
            f = open(os.path.join(res_dir, f"{ds}_s{a.seed}.txt"), "w")
            offl[ds] = (subprocess.Popen([sys.executable, "diag_phase1_offline.py", dump,
                                          os.path.join(res_dir, f"{ds}_s{a.seed}.json")], cwd=K.LBR_DIR,
                                         stdout=f, stderr=subprocess.STDOUT), dump, time.time())
        for ds, (p, dump, t0) in list(offl.items()):
            rc = p.poll()
            if rc is None:
                continue
            del offl[ds]
            status[ds] = "done" if rc == 0 else f"OFFLINE FAILED rc={rc}, xem p1_results/{ds}_s{a.seed}.txt"
            print(f"[offline] {ds}: {status[ds]} ({(time.time() - t0) / 60:.0f} phut)", flush=True)
            files = sorted(glob.glob(dump + "/task*.pt"))
            if files and not a.no_keep_dump:
                d = os.path.join(WORK, "p1_dump_last", os.path.basename(dump))
                os.makedirs(d, exist_ok=True)
                shutil.copy(files[-1], d)
            shutil.rmtree(dump, ignore_errors=True)
    for ds, s in status.items():
        print(f"[status] {ds}: {s}")
    for f in sorted(glob.glob(os.path.join(res_dir, "*.txt"))):
        print("\n=====", os.path.basename(f))
        print("".join(open(f).readlines()[-20:]))


if __name__ == "__main__":
    main()

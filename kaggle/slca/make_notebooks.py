"""Write two self-contained Kaggle notebooks (this folder's code is embedded as base64):
  1_chuan_bi_du_lieu.ipynb  CPU + Internet, builds slca_assets
  2_do_gpu.ipynb            GPU, Internet off, runs the measurements
Usage: python make_notebooks.py OUT_DIR"""
import base64, io, json, os, sys, tarfile

HERE = os.path.dirname(os.path.abspath(__file__))


def bundle():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz") as t:
        for n in ("slca_kaggle.py", "slca_lbr.py", "configs"):
            t.add(f"{HERE}/{n}", n)
    return base64.b64encode(buf.getvalue()).decode()


UNPACK = '''#@ Ô GIẢI NÉN CODE: không sửa gì ở ô này
import base64, io, os, tarfile
CODE_DIR = "/tmp/slca_code"
os.makedirs(CODE_DIR, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode("%s"))).extractall(CODE_DIR)
print("Đã giải nén code:", sorted(os.listdir(CODE_DIR)))'''

RUNNER = '''import subprocess, sys
def chay(args):
    """Run a command and print its output line by line."""
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="ignore")
    for line in p.stdout:
        print(line, end="", flush=True)
    return p.wait()
'''

PREP_MD = '''# Notebook 1: chuẩn bị dữ liệu (CPU, bật Internet)
Chỉ cần notebook này nếu nick chạy **không gắn được** `notebook9fa88ba9d2` của nick ththanhngahong. Nó không tốn giờ GPU.

Trước khi chạy: **Accelerator = None**, **Internet = On**, và gắn dataset `veeralakrishna/200-bird-species-with-11788-images` (ảnh CUB).'''

PREP_RUN = RUNNER + '''
import urllib.request
try:
    urllib.request.urlopen("https://github.com", timeout=20)
except Exception as e:
    raise RuntimeError(f"DỪNG: chưa có Internet ({e}). Mở Settings, bật Internet, rồi chạy lại.")
rc = chay([sys.executable, f"{CODE_DIR}/slca_kaggle.py", "--prepare", "--skip", "mocov3"])
A = "/kaggle/working/slca_assets"
need = ["READY", "data/cub_200.tar", "data/cars196.tar", "data/imagenet-r.tar", "data/cifar-100-python.tar.gz", "SLCA", "wheels", "weights"]
thieu = [n for n in need if not os.path.exists(f"{A}/{n}")]
if rc or thieu:
    raise RuntimeError(f"CHƯA XONG: mã lỗi {rc}, còn thiếu {thieu}. Chụp phần cuối màn hình gửi lại.")
print("XONG: đã tạo đủ slca_assets. Notebook 2 có thể gắn output của notebook này.")'''

GPU_MD = '''# Notebook 2: đo LBR (GPU, tắt Internet)
Chủ tài khoản tự chạy. Kaggle chỉ cho mỗi người một tài khoản.

Chỉ sửa **một dòng** `PHAN = ...` ở ô ngay dưới, rồi bấm **Save Version > Save & Run All (Commit)**.'''

GPU_CHOICE = '''#@ Ô CHỌN PHẦN CHẠY: chỉ sửa dòng PHAN
#   "A" = 10 task, đủ 4 bộ dữ liệu x 3 seed         (chạy đầu tiên)
#   "B" = 20 task, ImageNet-R, Cars, CUB x 3 seed   (chỉ khi còn quota)
#   "C" = 20 task, CIFAR-100 x 3 seed               (chỉ khi còn quota)
PHAN = "A"'''

GPU_CHECK = RUNNER + '''
#@ Ô KIỂM TRA: thiếu gì thì dừng ngay, chưa tốn giờ GPU đáng kể
import glob
assert PHAN in ("A", "B", "C"), 'PHAN phải là "A", "B" hoặc "C"'
hits = sorted(glob.glob("/kaggle/input/**/slca_assets/READY", recursive=True))
if not hits:
    print("Các đầu vào đang gắn:", glob.glob("/kaggle/input/*") + glob.glob("/kaggle/input/*/*"))
    raise RuntimeError("DỪNG: chưa thấy slca_assets. Gắn output của notebook dữ liệu (Add Input) rồi chạy lại.")
A = os.path.dirname(hits[0])
need = ["data/cub_200.tar", "data/cars196.tar", "data/imagenet-r.tar", "data/cifar-100-python.tar.gz", "SLCA", "wheels", "weights"]
thieu = [n for n in need if not os.path.exists(f"{A}/{n}")]
if thieu:
    raise RuntimeError(f"DỪNG: slca_assets thiếu {thieu}")
import torch
if not torch.cuda.is_available():
    raise RuntimeError("DỪNG: chưa bật GPU. Mở Settings > Accelerator, chọn GPU RTX Pro 6000.")
gb = torch.cuda.get_device_properties(0).total_memory / 2**30
print(f"Dữ liệu: {A}\\nGPU: {torch.cuda.get_device_name(0)}, {gb:.0f} GB")
if gb < 80:
    raise RuntimeError("DỪNG: cấu hình này mới chỉ được chạy trên RTX Pro 6000 (96 GB). Đổi Accelerator, "
                     "hoặc báo lại tên GPU đang có để sửa cấu hình.")
print("KIỂM TRA ĐẠT, bắt đầu chạy phần", PHAN)'''

GPU_RUN = '''#@ Ô CHẠY CHÍNH: không sửa gì ở ô này
DO = ["drift=ridge", "inf_scale=none", "abl=true", "abl_ldc=true", "abl_ldc_eye=true",
      "dacc=false", "drift_log=true", "mlp_log=true"]
VIEC = {"A": [("v12", ["imagenetr", "cars", "cub", "cifar"], [])],
        "B": [("v12t20", ["imagenetr", "cars", "cub"], ["init_cls=10", "increment=10"])],
        "C": [("v12t20", ["cifar"], ["init_cls=5", "increment=5"])]}
for tag, ds, them in VIEC[PHAN]:
    rc = chay([sys.executable, f"{CODE_DIR}/slca_kaggle.py", "--version", "lbr", "--tag", tag, "--set", *DO, *them,
               "--datasets", *ds, "--backbone", "in21k", "--seeds", "1993", "1996", "1997", "--parallel", "3",
               "--budget-hours", "11.0", "--echo"])
    print("Mã kết thúc:", rc)'''

GPU_PACK = '''#@ Ô ĐÓNG GÓI KẾT QUẢ
import json, zipfile
W, tag, ds = "/kaggle/working", VIEC[PHAN][0][0], VIEC[PHAN][0][1]
xong = [d + "_s" + str(s) for d in ds for s in (1993, 1996, 1997)
        if os.path.exists(f"{W}/results/lbr-{tag}_{d}_in21k_s{s}.json")]
with zipfile.ZipFile(f"{W}/ket_qua_lbr.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for pat in ("results/*.json", "stdout/*.txt", "slca_results.md"):
        for f in glob.glob(f"{W}/{pat}"):
            z.write(f, os.path.relpath(f, W))
if os.path.exists(f"{W}/slca_results.md"):
    print(open(f"{W}/slca_results.md").read())
print(f"PHẦN {PHAN}: xong {len(xong)}/{3 * len(ds)} lượt:", ", ".join(xong) or "chưa có lượt nào")
print("Tải file ket_qua_lbr.zip ở tab Output rồi gửi lại.")'''


def nb(cells, gpu):
    out = []
    for i, (kind, src) in enumerate(cells):
        c = {"cell_type": kind, "id": f"c{i}", "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        out.append(c)
    return {"cells": out, "nbformat": 4, "nbformat_minor": 5, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "gpu" if gpu else "none", "isGpuEnabled": gpu, "isInternetEnabled": not gpu,
                   "language": "python", "sourceType": "notebook", "dataSources": []}}}


if __name__ == "__main__":
    out, code = sys.argv[1], UNPACK % bundle()
    os.makedirs(out, exist_ok=True)
    for name, cells, gpu in (
            ("1_chuan_bi_du_lieu.ipynb", [("markdown", PREP_MD), ("code", code), ("code", PREP_RUN)], False),
            ("2_do_gpu.ipynb", [("markdown", GPU_MD), ("code", GPU_CHOICE), ("code", code), ("code", GPU_CHECK),
                                ("code", GPU_RUN), ("code", GPU_PACK)], True)):
        with open(f"{out}/{name}", "w", encoding="utf-8") as f:
            json.dump(nb(cells, gpu), f, ensure_ascii=False, indent=1)
        print(f"{out}/{name}", os.path.getsize(f"{out}/{name}"), "bytes")

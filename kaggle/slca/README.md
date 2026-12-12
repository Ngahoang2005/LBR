# SLCA++ Full gốc trên Kaggle

Code gốc: https://github.com/GengDavid/SLCA, ghim ở commit `169d4e6` (torch 2.x của Kaggle + timm 0.5.4, đã thử chạy được).

## SLCA++ Full là gì trong code
Repo gốc chỉ có config SLCA++ *hybrid* (LoRA). Bản *Full* trong paper = cùng thuật toán SLCA++ (Slow Learner, loss SCE, CA có co đặc trưng `fc_scale_mu=0.02`), nhưng fine-tune toàn bộ 85.8M tham số, lr backbone 1e-4, lr head 0.01.
Runner tạo bản Full như sau:
- `convnet_type = vit-b-p16` (không LoRA);
- `bcb_lrscale = 0.01` (0.01 × 0.01 = 1e-4);
- thêm khoá `full_ft: true`, một patch nhỏ mở lại `requires_grad` cho toàn bộ backbone sau bước đóng băng hybrid;
- các tham số còn lại (SCE a/b, weight decay, nhiệt độ logit-norm, số epoch) lấy nguyên từ config hybrid của từng dataset.

Config nằm ở `configs/`. Weight Sup-21K là file augreg `B_16-i21k-300ep-...npz`, cùng file với gói RSIAT.

## Notebook 1: `slca-assets` (CPU, bật Internet)
1. Cell 1: `!git clone -q -b claude/project-thread-nq5zaa https://github.com/Ngahoang2005/LBR /tmp/LBR`
2. Cell 2: `%run /tmp/LBR/kaggle/slca/slca_kaggle.py --prepare`
3. Bấm Save Version (Save & Run All). Output `slca_assets/` khoảng 5–6 GB gồm code SLCA, wheel timm 0.5.4, weight ViT in21k, MoCo v3 (nếu tải được), CUB (split chính thức 5994/5794), Cars (8144/8041) và ImageNet-R (split 24k/6k của PILOT).

## Notebook 2: GPU (RTX Pro 6000, tắt Internet)
Add Input: output của notebook `slca-assets`. Khi chạy tiếp (resume), thêm cả output của lần chạy GPU trước.
1. Cell 1: `import glob; A = glob.glob('/kaggle/input/**/slca_assets/READY', recursive=True)[0].rsplit('/', 1)[0]; print(A)`
2. Cell 2: `!python {A}/scripts/slca_kaggle.py --datasets cub cars --seeds 1993 1996 1997 --parallel 3`
   - ImageNet-R: `--datasets imagenetr`
   - MoCo v3: thêm `--backbone mocov3`
   - Giữ checkpoint cuối của mỗi run: thêm `--keep-ckpt`
3. Save Version. Kết quả nằm ở `/kaggle/working/slca_results.md` (in ra cuối log), log từng run nằm trong `stdout/`.

## Khác biệt có thể làm lệch số so với paper
- Cars: `split_car.py` của repo dùng file `mat2txt.txt` không được công bố, nên không kiểm tra được thứ tự lớp/split. Ở đây dùng split chính thức, thư mục lớp đặt theo chỉ số lớp chính thức.
- ImageNet-R: repo không công bố split. Ở đây dùng split 24k/6k của PILOT (giống RSIAT).
- Paper không có IN-A.
- TF32 được bật cho matmul để chạy nhanh hơn (sai khác số học rất nhỏ).
- `--version full hybrid` chạy cả bản Full (configs/) và bản hybrid LoRA gốc (exps/slcapp/ của repo); `--backbone in21k mocov3`.

## LBR v3 (tag `v3`): head x' + scale SLCA++ và scale suy luận hiệu chỉnh
Lệnh: `slca_kaggle.py --version lbr --tag v3 --set drift=procrustes mlp_lr_mult=0.1 anchor_lambda=10 xp_scale=true`
- Head báo cáo (Last/Avg chính) = CA từ x' bù drift có co đặc trưng của SLCA++ (`xp_scale=true`) + scale suy luận SLCA++.
- Mỗi task còn đánh giá thêm các head trên CÙNG backbone (dòng `[HEADS]`, lưu trong `heads` của json, bảng riêng trong `slca_results.md`):
  `xp/*` = CA không co (như v2b), `xps/*` = CA có co (như head báo cáo); đuôi `heur` = scale SLCA++, `none` = bỏ scale,
  `mu0.01/0.03/0.05` = quét cường độ scale cố định (chỉ để chẩn đoán), `dcal` = scale hiệu chỉnh bằng drift mô phỏng, `dcal0` = cùng cách khớp nhưng không mô phỏng drift.
- `dcal`: sai số của phép bù drift ở x' được đo mỗi task bằng leave-one-class-out trên ảnh task hiện tại (ρ_t, đơn vị phương sai trong lớp). Lớp học ở task τ có sai số tích luỹ γ = Σ_{k>τ} ρ_k. Tạo mẫu kiểm định x' ~ N(μ_c + δ, Σ_c), δ ~ N(0, γ_c Σ_c), đẩy qua block cuối hiện tại, rồi khớp scale cho từng task cũ + một nhiệt độ chung bằng CE cân bằng lớp. Không dùng ảnh cũ, không dùng đặc trưng train thật của task mới (khác `calib` của v2).

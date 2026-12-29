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

## LBR v4 (tag `v4`): lõi v1 + đo sai số drift tích luỹ thật cho scale suy luận
Lệnh: `slca_kaggle.py --version lbr --tag v4 --set drift=procrustes`
- Backbone = lõi v1 (x' + bù drift Procrustes): không MLP học chậm, không loss neo, không `res_beta`, không `calib`.
- Head báo cáo (Last/Avg chính) = CA từ x' bù drift, scale suy luận SLCA++ (đúng như v1, `lbr-xpd`). Bảng `[HEADS]` vẫn có `xp/*` và `xps/*`.
- Kiểu scale trong `[HEADS]`: `heur`, `none`, `mu0.01` (chẩn đoán), `dcal` (LOCO cũ, để so), và hai kiểu mới:
  - `dacc`: như `dcal` nhưng γ của tuổi k (số lần lớp đã bị bù drift) là sai số tích luỹ ĐO THẬT, không phải tổng LOCO từng bước.
  - `dsys`: thêm phần có hệ thống của sai số đo được: mean các lớp cùng task co về tâm task (κ), cả task lệch chung (goff), phần còn lại (gres), độ trải trong lớp tăng (η).
- Cách đo (không dùng ảnh cũ): sau mỗi task lưu backbone (fp16, file tạm ~170 MB, xoá khi xong run). Đầu task t, ảnh của task t chưa được học bởi θ_0..θ_{t-1}, giống hệt lớp cũ, và chưa dùng để khớp phép bù 1..t-1. Với mỗi j, lấy x' dưới θ_j, cho qua các phép bù j+1..t-1 đã lưu, so với x' thật dưới θ_{t-1} → sai số theo tuổi k = t-1-j. Tuổi lớn hơn phần đã đo thì ngoại suy tuyến tính theo tuổi (log κ, log η cũng tuyến tính).
- Dòng `[HEADS] task t measured drift error, age k` ghi số đo; `[DIAG] drift error x' task τ: TRUE ... | PRED ...` (sau task cuối) so sai số thật của lớp cũ (dùng ảnh train cũ, chỉ để chẩn đoán) với số dự đoán; `[DIAG] orcal` = scale khớp trên đặc trưng train thật của mọi lớp (oracle, cận trên của cách hiệu chỉnh scale).

## LBR v6 (tag v6): method x' + ridge, no inference scale, extra ablations

```
%run slca_kaggle.py --version lbr --tag v6 --set drift=ridge inf_scale=none abl=true abl_alphas=[0.1,10] abl_sdc=true dacc=false --datasets cub cifar --backbone in21k
```

- Reported head: Gaussians at x', drift compensated by the ridge map (`drift_alpha` 1.0), inference scales set to 1.
- `abl/*` heads on the same backbone: stale / Procrustes / ridge at f and x' (as v5, each in its own copy),
  SDC (Yu et al. 2020) at f and x', and ridge at x' with `drift_alpha` 0.1 and 10.
- `[COST]` log lines: time to fit the drift maps and transport the statistics per task.

## LBR v7 (tags v7, v7t20): SLDC as drift compensator on the same backbone; 20-task sequences

```
# 10 tasks, SLDC heads (alpha1 "lin" and alpha2 "wnl") at f and x' next to ridge and stale
%run slca_kaggle.py --version lbr --tag v7 --set drift=ridge inf_scale=none abl=true abl_proc=false abl_sldc=lin,wnl dacc=false --datasets cub cifar --backbone in21k
# 20 tasks: CIFAR 5/5 classes, CUB / IN-R / Cars 10/10 (Cars: 19 x 10 + 6)
%run slca_kaggle.py --version lbr --tag v7t20 --set init_cls=5 increment=5 drift=ridge inf_scale=none abl=true abl_proc=false abl_sldc=lin,wnl dacc=false --datasets cifar --backbone in21k
%run slca_kaggle.py --version lbr --tag v7t20 --set init_cls=10 increment=10 drift=ridge inf_scale=none abl=true abl_proc=false abl_sldc=lin,wnl dacc=false --datasets cub imagenetr cars --backbone in21k
```

## v8: SLDC backbone recipe (LoRA + feature distillation) and drift log

- `lora_rank=4` in `--set` switches the backbone to the LoRA ViT of the same pretrained weights
  (`convnet_type` gets `-lora`, `full_ft` off).
- `bb_recipe=sldc` trains the backbone like SLDC's official code: LoRA parameters only, AdamW lr 1e-4
  (head x10), wd 3e-5, cosine to lr/3, symmetric CE (0.5/0.5) on the current task's logits, feature KD
  from the previous backbone (MSE of final features, weight `kd_gamma`=1.0, + norm MSE `kd_norm`=0.1),
  epochs 5 (CIFAR) / 10 (IN-R) / 15 (CUB, Cars), override with `rc_epochs`.
- `drift_log=true` logs, after every task, the per-std error |mu_hat - mu| / sqrt(tr Sigma) of the stored
  means of all old classes vs their real means under the current backbone (real old data, measurement
  only), for stale, main and every ablation copy, at f and x'. They appear as heads `drift/<name>`
  (values x100; Last = after the final task).

```
# v8 LoRA + KD (SLDC recipe), 10 tasks
--version lbr --tag v8lora --set lora_rank=4 bb_recipe=sldc drift=ridge inf_scale=none abl=true abl_proc=false abl_sldc=lin,wnl dacc=false drift_log=true --datasets imagenetr cars cub cifar --backbone in21k --seeds 1993 1996 1997 --parallel 3
```

## v10: LDC as drift compensator, drift error by class age

- `abl_ldc=true` adds heads `abl/f_ldc`, `abl/xp_ldc`: Learnable Drift Compensation (Gomez-Villa et al.,
  ECCV 2024, github.com/alviur/ldc) as in the official code: a new `Linear(d, d, bias=False)` per task with the
  default PyTorch init, Adam 1e-3, 20 epochs, batch 128, MSE(P f_old, f_new) on the current task's train
  images, then mu <- P mu. Differences: cached test-transform features (no augmentation) and covariances
  transported as P Sigma P^T (CA samples Gaussians; LDC only keeps prototypes).
- `abl_ldc_eye=true` adds `abl/*_ldc_eye`: the same projector initialised at the identity.
- `drift_log=true` now also logs `[DRIFTAGE]` lines: per class age (current task minus the task the class was
  learned in), the per-std mean error and the relative covariance error |Sigma_hat - Sigma|_F / |Sigma|_F of
  every stored copy. `slca_results.md` gets a table per dataset (after the final task and averaged over tasks).

```
# v10, 10 tasks (same heads as v9 + LDC)
--version lbr --tag v10 --set drift=ridge inf_scale=none abl=true abl_sdc=true abl_sldc=lin,wnl abl_ldc=true abl_ldc_eye=true dacc=false drift_log=true --datasets cub cifar --backbone in21k --seeds 1993 1996 1997 --parallel 3
```

## Official SLDC code (beta_2 reproduction)

`sldc_official/` is the official SLDC repository (github.com/raoxuan98-hash/sldc, commit 69884965), unchanged.
`sldc_official_kaggle.py` runs it on the same bundle as `slca_kaggle.py` (same data folders, in21k / MoCo v3
weights, seeds 1993/1996/1997, PyCIL class order). At run time it only switches auxiliary data off (paper
Table 1 "beta_2-SLDC" rows have no auxiliary data; "+ADE" rows do), switches linear compensation (beta_1) on,
sets the data-loader workers and makes the safetensors import optional. Each run gets its own copy of the code.

```
%run sldc_official_kaggle.py --datasets cars --backbone mocov3                      # Cars MoCo, 3 seeds
%run sldc_official_kaggle.py --datasets imagenetr cars cub cifar --backbone in21k   # 4 datasets
```
Results: `sldc_results/*.json` (per-task curves of original / beta1_linear / beta2_weak_nonlinear) and
`sldc-official` lines in the log.

`--ridge` adds two heads to the official run (`sldc_ridge_patch.py`, imported first by the run copy of
main_sldc.py): our ridge drift map (alpha 1.0) with Gaussians at f (`ridge_f`) and at x' pushed through
the current last-block MLP (`ridge_xp`, the LBR method). They reuse SLDC's before/after features, cached
noise and classifier refinement, and restore the random state afterwards, so the official heads follow
the same random stream as without `--ridge`.
```
%run sldc_official_kaggle.py --ridge --tag ridge --datasets imagenetr cars cub cifar --backbone mocov3
```

## v11: share of the drift at f that comes from the last-block MLP

`mlp_log=true` logs `[MLPDRIFT]` after every task: real old train images (measurement only), old x' pushed through the
current last-block MLP vs the current f, for one task ("step") and since the class was learned ("cum", per class age).
`quiet_eval=true` skips the accuracies printed during training. CA with the true statistics at f and at x' is already in the
`[DIAG]` lines (`OrG_f`, `OrG_xp`) after the last task.
```
--version lbr --tag v11 --set drift=ridge inf_scale=none heads_eval=false mlp_log=true quiet_eval=true --datasets cars --backbone in21k --seeds 1993 --parallel 1 --echo
```

## Notebooks to import (v12: heads, LDC, class age and MLP share in one run)

`python make_notebooks.py OUT_DIR` writes `1_chuan_bi_du_lieu.ipynb` (CPU + Internet, builds `slca_assets`) and
`2_do_gpu.ipynb` (GPU, Internet off). The code of this folder is embedded, so run it again after every code change.

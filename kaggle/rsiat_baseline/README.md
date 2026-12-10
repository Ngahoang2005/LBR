# Chạy lại RSIAT gốc trên Kaggle (baseline cho LBR)

Mục tiêu: chạy đúng code RSIAT gốc (github.com/zjrzjrz/RSIAT, commit `9401303`) với đúng 6 config của
Table 1 trong paper (ViT-B/16-IN21K, seed 1993), trên GPU Kaggle, có checkpoint để chạy qua nhiều phiên 12 giờ.

## Các file

- `rsiat_resumable.py`: chạy lại y hệt `trainer.py::_train` của RSIAT, dùng nguyên `Learner`, `DataManager`
  và các file `exps/adapter_*.json`. Chỉ thêm:
  - checkpoint sau mỗi task (mạng, RAE, class mean/cov, trạng thái RNG). Đã kiểm tra trên CPU: chạy 1 task,
    dừng, chạy tiếp cho trọng số, mean, cov giống hệt (sai khác 0) so với chạy liền một mạch;
  - dừng sạch trước một task không kịp chạy trong giới hạn thời gian (mã thoát 3 = tạm dừng);
  - `displacement` tính theo từng lớp cũ (cùng công thức, cùng kết quả; bản gốc cần khoảng 20 GB RAM trên OmniBenchmark);
  - gradient checkpointing tuỳ chọn (tính lại chính xác, chỉ bật tự động khi GPU dưới 20 GB và batch từ 64).
- `kaggle_driver.py`: cài đặt, lấy dữ liệu, chạy nhiều tập song song trên một GPU, in bảng so với paper.
  - `--prepare`: tạo gói offline `rsiat_assets/` (code RSIAT, wheel timm 0.6.12 + easydict, trọng số ViT-B/16 IN21K,
    5 tập dữ liệu từ link của LAMDA-PILOT, CIFAR-100). Chạy trong notebook có Internet, không cần GPU.
  - không có `--prepare`: chạy thí nghiệm; nếu thấy `rsiat_assets` trong `/kaggle/input` thì chạy offline.
  - timm 0.6.12 không import được trên Python 3.11 trở lên; driver sửa 2 dòng dataclass trong `timm/models/maxxvit.py`
    (không liên quan ViT).

## Cách chạy

1. Notebook `rsiat-assets` (Internet bật, không GPU), một ô:
   ```
   !git clone -q -b claude/project-thread-cfj4ks https://github.com/Ngahoang2005/LBR /tmp/LBR
   %run /tmp/LBR/kaggle/rsiat_baseline/kaggle_driver.py --prepare
   ```
   Save Version (Save & Run All). Output khoảng 15 GB.
2. Notebook chạy (GPU RTX Pro 6000; notebook của cuộc thi bắt buộc tắt Internet). Add Input, chọn output
   của `rsiat-assets`, rồi một ô:
   ```
   import glob
   DRIVER = glob.glob('/kaggle/input/**/rsiat_assets/scripts/kaggle_driver.py', recursive=True)[0]
   %run $DRIVER --parallel 3 --budget-hours 11.3
   ```
   Save Version. Mặc định chạy cả 6 tập, tập dài trước. Kết quả: `results/*.json`, log gốc ở
   `RSIAT/logs/adapter/...`, stdout từng tập ở `stdout/`.
3. Nếu hết 12 giờ mà chưa xong: Add Input thêm output của version vừa chạy, Save Version lại. Driver tự
   tìm `ckpt/` trong input và chạy tiếp từ task cuối đã xong; tập nào có `results/<tập>.json` thì bỏ qua.

Tuỳ chọn: `--datasets imageneta cub`, `--seeds 1993 1994 1995`, `--parallel N`, `--grad-ckpt on|off|auto`.

## Số trong paper (Table 1, Avg / Last)

| CIFAR B0I10 | IN-R B0I20 | IN-A B0I20 | OmniBench B0I30 | CUB B0I10 | VTAB B0I10 |
|---|---|---|---|---|---|
| 95.15 / 92.20 | 86.92 / 82.75 | 74.89 / 66.23 | 86.42 / 81.27 | 93.99 / 90.59 | 94.65 / 94.69 |

Ghi chú: paper chạy trên RTX 4090; khác GPU và phiên bản torch có thể lệch kết quả một chút dù cùng seed.

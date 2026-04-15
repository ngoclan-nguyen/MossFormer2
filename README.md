# MossFormer2 Speech Separation — Train trên H100

Train MossFormer2_SS_16K trên Libri2Mix 16kHz theo đúng config của tác giả.

**Server:** 1× H100, CUDA 12.8, Ubuntu 24.04

---

## Cấu trúc thư mục

```text
mossformer2-train/
├── setup.sh
├── train.sh
├── requirements.txt
├── mossformer2_train.ipynb
├── MossFormer2_SS_16K.yaml ← tự sinh sau Cell 3
├── data/
│ └── scp/ ← tự sinh
├── checkpoints/
│ └── MossFormer2_SS_16K/ ← tự sinh
├── logs/ ← tự sinh
├── train.log
├── ClearerVoice-Studio/ ← clone tự động
└── (thư mục dataset)
```

---

## Hướng dẫn chạy từng bước

### Bước 1 — Upload và giải nén dataset

Bạn đang upload file zip. Sau khi upload xong, hãy giải nén:

```bash
cd ~/data
unzip libri2mix_16k.zip -d Libri2Mix/          # thay tên file zip nếu khác
```

Kiểm tra số lượng file (phải ra khoảng 13.900 thì mới đúng):

```bash
ls ~/data/Libri2Mix/wav16k/min/train-100/mix_clean/ | wc -l
```

### Bước 2 — Cài môi trường (chạy 1 lần)

```bash
cd ~/mossformer2-train
bash setup.sh
```

### Bước 3 — Mở JupyterLab

```bash
conda activate mossformer2
jupyter lab
```

_Sau đó, mở file `mossformer2_train.ipynb`_

### Bước 4 — Chạy notebook theo thứ tự

Mở notebook và chạy lần lượt các cell theo lịch trình sau:

| Cell  | Việc cần làm                  | Chạy lại khi nào          |
| :---- | :---------------------------- | :------------------------ |
| **1** | Khai báo đường dẫn + kiểm tra | Mỗi lần mở notebook       |
| **2** | Tạo SCP files                 | 1 lần duy nhất            |
| **3** | Sửa config (thêm path)        | 1 lần duy nhất            |
| **4** | Train (khởi động)             | Mỗi lần train hoặc resume |
| **5** | Monitor log & GPU             | Bất kỳ lúc nào            |
| **6** | Evaluate                      | Sau khi train xong        |

### Bước 5 — Train bằng script (không cần Jupyter)

Sau khi chạy xong Cell 1-2-3, bạn có thể chuyển sang train bằng script thông qua terminal:

```bash
conda activate mossformer2
cd ~/mossformer2-train
bash train.sh
```

**Khuyến nghị:** Nên dùng `tmux` để tiến trình train không bị mất khi mất kết nối SSH:

```bash
tmux new -s mossformer2
conda activate mossformer2
bash train.sh
# Nhấn Ctrl + B, sau đó nhấn D để detach khỏi session
```

### Bước 6 — Resume training

Chỉ cần chạy lại **Cell 4** trong notebook hoặc chạy lại `bash train.sh`.
Solver sẽ tự động đọc `last_checkpoint` nhờ thiết lập `train_from_last_checkpoint: 1` trong file config.

### Bước 7 — Monitor

- **Xem log realtime:** `tail -f train.log`
- **Xem GPU:** `watch -n 2 nvidia-smi`
- **Mở TensorBoard** (nếu có): `tensorboard --logdir logs/ --port 6006`

---

## Lưu ý quan trọng

- **Tuyệt đối không sửa hyperparameter** trong file config (batch_size, learning rate, max_epoch… cần giữ nguyên theo thiết lập của tác giả).
- Server chỉ có 1 GPU H100 → dùng thiết lập single GPU là chính xác.
- Checkpoint được lưu tại: `checkpoints/MossFormer2_SS_16K/`
- Kết quả evaluate nằm ở: `checkpoints/MossFormer2_SS_16K/eval_results.json`

> **Tham khảo paper:** MossFormer2 (ICASSP 2024)

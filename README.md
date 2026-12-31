# Phát hiện ảnh AI

Bài tập lớn môn Thị giác máy tính, học kỳ 261, 2026 - 2027.

- GVHD: TS. Phạm Việt Cường
- SVTH: Nguyễn Tấn Minh Tiền, Nguyễn Đình Tấn, Đặng Anh Khoa

Nhóm làm tiếp từ [UniversalFakeDetect](https://github.com/WisconsinAIVision/UniversalFakeDetect) (Ojha et al., CVPR 2023). CLIP ViT-L/14 vẫn giữ nguyên, chỉ train một lớp linear phía sau. Những chỗ nhóm thay đổi so với bài báo:

- Train lại trên OpenFake v2, có ảnh AI của 74 mô hình sinh ảnh.
- Bài báo chỉ cắt ô giữa ảnh. Nhóm dùng thêm ảnh thu nhỏ và tối đa 16 ô 224 × 224 rải đều trên ảnh.
- Chọn lại ngưỡng thay vì để 0,5, vì ở 0,5 model hay báo nhầm ảnh thật thành ảnh AI.

## Phương pháp

| Phương pháp | Cách dùng đặc trưng |
|---|---|
| `center` | Chỉ ô giữa, giống bài báo gốc |
| `both` | Ô giữa + ảnh thu nhỏ |
| `tiles_mean` | Trung bình các ô + ảnh thu nhỏ, `predict.py` dùng mặc định |
| `tiles_drop` | Giống `tiles_mean` nhưng lúc train bỏ bớt ô ngẫu nhiên |
| `tiles_vote` | Phân loại từng ô rồi lấy trung bình xác suất |

## Kết quả

Các số dưới đây lấy ở ngưỡng 0,5. Acc là trung bình của độ chính xác trên ảnh thật và trên ảnh AI.

| Phương pháp | core_test AP | core_test Acc | Reddit AP | Reddit Acc |
|---|---|---|---|---|
| Model gốc | 46,2 | 47,4 | 36,2 | 37,2 |
| `center` | 94,8 | 83,9 | 92,0 | 83,1 |
| `both` | 98,2 | 90,8 | 95,6 | 89,4 |
| `tiles_mean` | 98,6 | 90,3 | 97,5 | 92,8 |
| `tiles_drop` | 98,6 | 90,6 | 97,7 | 93,2 |
| `tiles_vote` | 93,2 | 82,6 | 97,2 | 93,7 |

Khi nâng ngưỡng của `tiles_mean` lên 0,77, tỉ lệ nhận nhầm ảnh thật trên core_test còn 7,5% (trước là 17,7%), nhưng trên Reddit model chỉ còn nhận ra 79,0% ảnh AI (trước là 92,7%).

ROC AUC trên 2.500 ảnh test của NTIRE 2026:

| Phương pháp | Dữ liệu huấn luyện | Ảnh sạch | Ảnh bị biến đổi |
|---|---|---|---|
| Model gốc | ProGAN | 0,386 | 0,400 |
| `center` | OpenFake | 0,626 | 0,585 |
| `both` | OpenFake | 0,711 | 0,649 |
| `tiles_mean` | OpenFake | 0,593 | 0,629 |
| `tiles_drop` | OpenFake | 0,617 | 0,635 |
| `tiles_vote` | OpenFake | 0,563 | 0,592 |
| `both` | OpenFake + NTIRE | 0,804 | 0,667 |
| `tiles_mean` | OpenFake + NTIRE | 0,818 | 0,657 |

Kết quả đầy đủ của từng lần chạy nằm trong `results/`:

- `results_6methods.txt`: core_test và Reddit, train trên OpenFake
- `results_ntire.txt`, `results_mix_ntire.txt`: NTIRE, train trên OpenFake và OpenFake + NTIRE
- `results_mix_openfake.txt`: core_test và Reddit, train trên OpenFake + NTIRE
- `results_ntireonly_*.txt`: chỉ train trên NTIRE
- `results_calibration*.txt`: chọn ngưỡng
- `results_ntire_probe.txt`: AUC cùng nguồn và khác nguồn trên NTIRE
- `results_core_reddit.txt`, `results_e100.txt`: các lần chạy trước đó

## Cài đặt

```bash
conda create -n ufd python=3.10 -y
conda activate ufd
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

Lần đầu chạy sẽ tải CLIP ViT-L/14 về máy, khoảng 890 MB.

## Cách chạy

Dự đoán bằng checkpoint có sẵn trong repo:

```bash
python predict.py path/to/image_or_folder --threshold 0.77 --heatmap heatmaps/
```

Huấn luyện và đánh giá trên OpenFake, Reddit: chạy `kaggle/openfake_tiles.ipynb` trên Kaggle, giải nén các file `.pt` vào `../datasets/openfake_tiles/`, rồi

```bash
python tools/train_tiles.py
python tools/eval_baseline.py
python tools/calibrate.py
```

Đánh giá trên NTIRE 2026: chạy `kaggle/ntire_features.ipynb` trên Kaggle, giải nén các file `.pt` vào cùng thư mục, rồi

```bash
python tools/eval_ntire.py
python tools/train_tiles.py --train core_train ntire_train --out_dir checkpoints/tiles_ntire
python tools/eval_ntire.py --ckpt_dir checkpoints/tiles_ntire
python tools/ntire_probe.py
```

## Tài liệu tham khảo

- U. Ojha, Y. Li, Y. J. Lee. *Towards Universal Fake Image Detectors that Generalize Across Generative Models*. CVPR 2023.
- A. Radford et al. *Learning Transferable Visual Models From Natural Language Supervision*. ICML 2021.
- OpenFake. [arXiv:2509.09495](https://arxiv.org/abs/2509.09495). [Dữ liệu](https://huggingface.co/datasets/ComplexDataLab/OpenFake).
- A. Gushchin et al. *NTIRE 2026 Challenge on Robust AI-Generated Image Detection in the Wild*. CVPR Workshops 2026. [Dữ liệu](https://huggingface.co/datasets/deepfakesMSU/NTIRE-RobustAIGenDetection-test-public).

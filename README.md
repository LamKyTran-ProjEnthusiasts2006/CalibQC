# CalibQC

Đánh giá thực nghiệm ước lượng độ bất định và dự đoán chọn lọc cho phân đoạn lỗi bề mặt công nghiệp dưới dịch chuyển phân phối. Đồ án DS201.R11.

## Cài đặt

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest
```

## Dữ liệu

Lấy [KolektorSDD2](https://www.vicos.si/resources/kolektorsdd2/) (853 MB, giấy phép CC BY-NC-SA 4.0), rồi kiểm dữ liệu, chia Train/Val và tính K:

```powershell
python scripts/fetch_data.py --root data/KolektorSDD2
python scripts/prepare_data.py --root data/KolektorSDD2 --preview outputs/preview.png
```

`prepare_data.py` dừng với mã lỗi 1 nếu số ảnh không khớp 246/2.085 (train) và 110/894 (test). File zip gốc có lẫn bản sao `train/10301 (copy).png`; script bỏ qua file này.

Commit `configs/split.json` và `configs/data_report.json` sau khi chạy. Không commit ảnh.

## Train chung trên Colab hoặc Kaggle

1. Push repo này lên GitHub. Repo riêng tư thì mỗi người lưu token chỉ đọc vào Secrets với tên `GITHUB_TOKEN`.
2. Tạo thư mục `CalibQC` trên Google Drive, chia sẻ cho người kia, cả hai thêm shortcut vào My Drive.
3. Mở [notebooks/cloud_runner.ipynb](notebooks/cloud_runner.ipynb), điền ô 1 (`MEMBER`, `REPO_URL`), chạy các ô 2 đến 6.

Ai train lượt nào nằm ở `configs/runs.json`. Xem tiến độ cả nhóm:

```powershell
python scripts/runs.py status --shared-dir <thư mục CalibQC>/runs
```

## Trạng thái

| Phần | Trạng thái |
| --- | --- |
| `src/`: `dataset.py`, `model.py`, `losses.py`, `uncertainty.py`, `metrics.py` | Xong, có test |
| `scripts/`: `prepare_data.py`, `fetch_data.py`, `runs.py`, `train.py` | Xong, có test |
| Các file `.py` khác | Mới có mô tả, chưa có code |

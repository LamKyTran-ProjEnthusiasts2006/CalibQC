# CalibQC

Trạm kiểm tra lỗi bề mặt bằng thị giác máy tính, kèm nghiên cứu so sánh 5 cách ước lượng độ bất định. Đồ án DS201.R11.

Mỗi ảnh sản phẩm nhận một trong ba quyết định:

| Quyết định | Khi nào |
| --- | --- |
| **FAIL** | Điểm lỗi `s ≥ τ` |
| **REVIEW** | `s < τ` nhưng mô hình không chắc chắn (`u ≥ θ`), hoặc ảnh từ camera bất thường |
| **PASS** | Còn lại |

Người kiểm chỉ xem ảnh REVIEW, khoảng 10% số ảnh. Phần nghiên cứu đo xem chọn ảnh REVIEW theo độ bất định có bắt được nhiều lỗi bị bỏ sót hơn việc chỉ hạ ngưỡng không, trên ảnh sạch và 12 điều kiện sự cố camera. Kết quả đó quyết định cấu hình của trạm.

## Cấu trúc

```text
src/        thư viện: dataset, shifts, model (U-Net + ResNet-34), losses, uncertainty, metrics, stats,
            quality (kiểm ảnh), decision (PASS/FAIL/REVIEW), predictor, checkpoints
scripts/    mỗi bước của pipeline là một lệnh (xem dưới)
app/        sản phẩm: giao diện Gradio, nhật ký SQLite, camera giả lập
notebooks/  cloud_runner.ipynb: chạy các bước cần GPU trên Colab Pro
paper/      báo cáo LaTeX IEEE
tests/      pytest, chạy trên CPU
```

## Cài đặt

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest
```

## Dữ liệu

[KolektorSDD2](https://www.vicos.si/resources/kolektorsdd2/) (853 MB, giấy phép CC BY-NC-SA 4.0). Repo không chứa ảnh.

```powershell
python scripts/fetch_data.py --root data/KolektorSDD2
python scripts/prepare_data.py --root data/KolektorSDD2 --preview outputs/preview.png
```

`prepare_data.py` dừng nếu số ảnh không khớp 246/2.085 (train) và 110/894 (test). Cách chia Train/Val nằm ở `configs/split.json`.

Bộ thứ hai, [Magnetic Tile Defect](https://github.com/abin24/Magnetic-tile-defect-datasets.) (108 MB, trích dẫn bài báo gốc khi dùng), được chuyển về cùng định dạng và chia phân tầng theo loại lỗi:

```powershell
git clone https://github.com/abin24/Magnetic-tile-defect-datasets..git data/mt_raw
python scripts/prepare_mt.py --raw data/mt_raw
```

Mọi script nhận `--dataset ksdd2` (mặc định) hoặc `--dataset mt`; cấu hình của Magnetic Tile nằm ở `configs/mt/`.

## Pipeline

| Bước | Lệnh | Chạy ở |
| --- | --- | --- |
| 1. Train 11 lượt (5 seed Baseline, 5 seed EDL, thử `λ_max`) | `scripts/runs.py train` gọi `scripts/train.py` | Colab Pro |
| 2. Chấm Val, 13 điều kiện | `scripts/evaluate.py --split val` | Colab Pro |
| 3. Khoá `T`, `τ`, `θ`, ngưỡng chất lượng ảnh | `scripts/calibrate_and_lock.py` → `configs/locked_params.json`, tag `locked` | Colab Pro, rồi commit ở máy |
| 4. Chấm Test | `scripts/evaluate.py --split test --locked ...` (chỉ chạy ở tag `locked`) | Colab Pro |
| 5. Bảng, hình, thống kê, cấu hình sản phẩm | `scripts/make_tables_figures.py` → `product_choice.json` | Colab Pro hoặc máy |
| 6. Chạy sản phẩm | `python -m app ...` | Laptop, CPU |

Các bước 1–5 đều có sẵn trong [notebooks/cloud_runner.ipynb](notebooks/cloud_runner.ipynb): mở trên Colab Pro, chọn GPU, bật cờ ở ô 1. Kết quả ghi vào thư mục `CalibQC` trên Google Drive, nên bị ngắt thì chạy lại để làm tiếp.

Xem ảnh ở 12 điều kiện sự cố camera:

```powershell
python scripts/preview_shifts.py --out outputs/shifts_preview.png
```

## Chạy sản phẩm

Sau khi có kết quả: tải các thư mục lượt train (chỉ cần `best_weights.pt`) và `product_choice.json` từ Drive về máy.

```powershell
python -m app --runs-dir <runs> --locked configs/locked_params.json --choice <product_choice.json>
```

Mở http://127.0.0.1:7860. Bốn màn hình: Dây chuyền (ảnh từ thư mục hoặc camera giả lập có bật sự cố), Hàng chờ kiểm, Dashboard, Cấu hình. Nhật ký nằm ở `outputs/app/calibqc.db`.

Chưa có kết quả train thì `python -m app` vẫn mở được giao diện, với mô hình chưa train và ngưỡng tạm tính trên vài ảnh Val. Giao diện ghi rõ cảnh báo này.

## Trạng thái

| Phần | Trạng thái |
| --- | --- |
| Code toàn bộ pipeline và sản phẩm | Xong, có test |
| Train, chấm, khoá cấu hình | Chưa chạy |
| Báo cáo | Có Giới thiệu, Liên quan, Phương pháp, Thiết lập, Hệ thống; chờ kết quả |

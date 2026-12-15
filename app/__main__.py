"""Giao diện web của CalibQC (Gradio), chạy ở máy, không cần mạng.

    python -m app --runs-dir RUNS --locked configs/locked_params.json --choice OUT/product_choice.json
    python -m app                     # xem thử: mô hình chưa train, ngưỡng tạm tính trên vài ảnh Val

Bốn màn hình: Dây chuyền, Hàng chờ kiểm, Dashboard, Cấu hình. Logic nằm ở app/service.py;
file này chỉ nối nút bấm với logic.
"""
import argparse
import json
import sys
from pathlib import Path

import gradio as gr
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.service import BUDGETS, InspectionService, quick_calibrate  # noqa: E402
from app.simulator import folder_images, stream  # noqa: E402
from app.store import Store  # noqa: E402
from src.dataset import SPLIT_FILE  # noqa: E402
from src.datasets import DATASETS, get_dataset  # noqa: E402
from src.model import CalibUNet  # noqa: E402
from src.predictor import Predictor  # noqa: E402
from src.shifts import SHIFT_PARAMS  # noqa: E402

SHIFT_LABELS = {"clean": "Không có sự cố", "gaussian_noise": "Nhiễu cảm biến", "motion_blur": "Rung, mờ",
                "low_contrast": "Thiếu sáng", "specular_glare": "Chói đèn"}
LINE_HEADERS = ["#", "Ảnh", "Quyết định", "s", "u", "Lý do", "Lỗi thật (giả lập)"]
QUEUE_HEADERS = ["#", "Ảnh", "u", "s", "Lý do"]


def _label(value):
    return {None: "", 0: "không", 1: "có"}.get(value, "")


def _line_row(r):
    return [r["id"], r["image_id"], r["decision"], round(r["s"], 3), round(r["u"], 3), r["reason"], _label(r["true_label"])]


def build_app(service, data_root, split_file=SPLIT_FILE, info=None, banner=""):
    info = info or {}

    def run_line(source, split, shift, severity, folder, count):
        if source == "Thư mục ảnh":
            if not folder or not Path(folder).is_dir():
                raise gr.Error("Nhập đường dẫn một thư mục có ảnh")
            items, shift, severity = folder_images(folder, int(count)), "clean", 0
        else:
            severity = 0 if shift == "clean" else int(severity)
            items = stream(data_root, split, shift, severity, limit=int(count), split_file=split_file, shuffle_seed=0,
                           pad_size=service.predictor.pad_size)
        rows = []
        for image_id, img, label in items:
            try:
                r = service.process(img, image_id, source, shift, severity, label)
            except ValueError as error:  # ảnh lớn hơn khung của mô hình
                gr.Warning(str(error))
                continue
            rows.insert(0, _line_row(r))
            latest = f"**{r['decision']}** · ảnh `{image_id}` · {r['reason']} · {r['seconds']:.2f} s"
            yield (str(service.map_path(r["id"], "img")), str(service.map_path(r["id"], "prob")),
                   str(service.map_path(r["id"], "unc")), latest, rows)

    def load_queue():
        queue = service.store.queue()
        rows = [[r["id"], r["image_id"], round(r["u"], 3), round(r["s"], 3), r["reason"]] for r in queue]
        choices = [str(r["id"]) for r in queue]
        return rows, gr.Dropdown(choices=choices, value=choices[0] if choices else None)

    def show_item(inspection_id):
        if not inspection_id:
            return None, None, None, "Hàng chờ trống."
        r = service.store.get(inspection_id)
        truth = f" · lỗi thật (chỉ có ở giả lập): **{_label(r['true_label'])}**" if r["true_label"] is not None else ""
        text = f"Ảnh `{r['image_id']}` · {r['reason']}{truth}"
        return (str(service.map_path(r["id"], "img")), str(service.map_path(r["id"], "prob")),
                str(service.map_path(r["id"], "unc")), text)

    def review(inspection_id, label):
        if not inspection_id:
            raise gr.Error("Chưa chọn ảnh")
        service.store.set_review(inspection_id, label)
        rows, dropdown = load_queue()
        return rows, dropdown, f"Đã ghi ảnh #{inspection_id}: {'có lỗi' if label else 'không lỗi'}."

    def dashboard():
        sm = service.store.summary(budget=float(service.budget))
        c = sm["counts"]
        alerts = "\n".join(f"- ⚠ {a}" for a in sm["alerts"]) or "- Không có cảnh báo."
        text = (f"### Tổng {sm['total']} ảnh\n\n"
                f"| PASS | FAIL | REVIEW | Đã kiểm | Lỗi người kiểm bắt được |\n|---|---|---|---|---|\n"
                f"| {c['PASS']} | {c['FAIL']} | {c['REVIEW']} ({100 * sm['review_rate']:.1f}%) | {sm['reviewed']} "
                f"| {sm['defects_caught']} |\n\n"
                f"Ngân sách người kiểm: **{100 * float(service.budget):.0f}%** · REVIEW trong 50 ảnh gần nhất: "
                f"{100 * sm['review_rate_window']:.0f}% · ảnh bất thường: {100 * sm['abnormal_rate_window']:.0f}%\n\n"
                f"**Cảnh báo**\n\n{alerts}")
        return text, [_line_row(r) for r in service.store.recent(50)]

    def set_budget(value):
        service.budget = value
        return config_text()

    def config_text():
        p = service.predictor
        lines = [f"- Phương pháp: **{p.method}**, điểm bất định cấp ảnh: **{p.score}**",
                 f"- Ngưỡng FAIL τ = {p.tau:.4f}",
                 f"- Ngưỡng REVIEW θ theo ngân sách: " + ", ".join(f"{float(b) * 100:.0f}% → {v:.4f}" for b, v in p.theta.items()),
                 f"- Đang dùng ngân sách **{float(service.budget) * 100:.0f}%**, θ = {service.theta:.4f}",
                 *[f"- {k}: {v}" for k, v in info.items()]]
        return "\n".join(lines)

    with gr.Blocks(title="CalibQC") as demo:
        gr.Markdown(f"# CalibQC · trạm kiểm tra lỗi bề mặt\n{banner}")
        with gr.Tab("Dây chuyền"):
            with gr.Row():
                with gr.Column(scale=1, min_width=240):
                    source = gr.Radio(["Camera giả lập", "Thư mục ảnh"], value="Camera giả lập", label="Nguồn ảnh")
                    split = gr.Dropdown(["test", "val"], value="test", label="Tập ảnh của camera giả lập")
                    shift = gr.Dropdown([(v, k) for k, v in SHIFT_LABELS.items()], value="clean", label="Sự cố camera")
                    severity = gr.Slider(1, 3, value=2, step=1, label="Mức độ sự cố")
                    folder = gr.Textbox(label="Thư mục ảnh (khi chọn nguồn thư mục)")
                    count = gr.Slider(1, 300, value=20, step=1, label="Số ảnh")
                    run = gr.Button("Chạy", variant="primary")
                with gr.Column(scale=3):
                    with gr.Row():
                        img = gr.Image(label="Ảnh", type="filepath", height=360)
                        prob = gr.Image(label="Xác suất lỗi", type="filepath", height=360)
                        unc = gr.Image(label="Độ bất định", type="filepath", height=360)
                    latest = gr.Markdown()
                    table = gr.Dataframe(headers=LINE_HEADERS, interactive=False, wrap=True)
            run.click(run_line, [source, split, shift, severity, folder, count], [img, prob, unc, latest, table])

        with gr.Tab("Hàng chờ kiểm"):
            gr.Markdown("Ảnh mô hình cho qua nhưng không chắc chắn, hoặc ảnh từ camera bất thường. "
                        "Ảnh bất định cao nhất ở trên.")
            with gr.Row():
                refresh = gr.Button("Tải lại hàng chờ")
                pick = gr.Dropdown(label="Ảnh đang xem (#)", choices=[])
            q_table = gr.Dataframe(headers=QUEUE_HEADERS, interactive=False, wrap=True)
            with gr.Row():
                q_img = gr.Image(label="Ảnh", type="filepath", height=360)
                q_prob = gr.Image(label="Xác suất lỗi", type="filepath", height=360)
                q_unc = gr.Image(label="Độ bất định", type="filepath", height=360)
            q_text = gr.Markdown()
            with gr.Row():
                yes = gr.Button("Có lỗi", variant="stop")
                no = gr.Button("Không lỗi")
            status = gr.Markdown()
            refresh.click(load_queue, None, [q_table, pick])
            pick.change(show_item, pick, [q_img, q_prob, q_unc, q_text])
            yes.click(lambda i: review(i, 1), pick, [q_table, pick, status])
            no.click(lambda i: review(i, 0), pick, [q_table, pick, status])

        with gr.Tab("Dashboard"):
            d_refresh = gr.Button("Cập nhật")
            d_text = gr.Markdown()
            d_table = gr.Dataframe(headers=LINE_HEADERS, interactive=False, wrap=True, label="50 ảnh gần nhất")
            d_refresh.click(dashboard, None, [d_text, d_table])

        with gr.Tab("Cấu hình"):
            budget = gr.Radio(list(BUDGETS), value=service.budget, label="Ngân sách người kiểm (tỷ lệ số ảnh)")
            c_text = gr.Markdown(config_text())
            budget.change(set_budget, budget, c_text)
        demo.load(dashboard, None, [d_text, d_table])
    return demo


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", help="thư mục các lượt train; bỏ trống thì dùng mô hình chưa train")
    parser.add_argument("--locked", help="configs/locked_params.json; bỏ trống thì tính ngưỡng tạm")
    parser.add_argument("--choice", help="product_choice.json từ make_tables_figures.py")
    parser.add_argument("--method", choices=["softmax", "mc_dropout", "edl"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dataset", choices=list(DATASETS), default="ksdd2")
    parser.add_argument("--data", help="mặc định: thư mục ảnh của bộ dữ liệu")
    parser.add_argument("--db", default=str(ROOT / "outputs" / "app" / "calibqc.db"))
    parser.add_argument("--port", type=int, default=7860)
    cfg = parser.parse_args(argv)
    spec = get_dataset(cfg.dataset)
    cfg.data = cfg.data or str(spec.data_root)

    method = cfg.method or (json.loads(Path(cfg.choice).read_text(encoding="utf-8"))["method"] if cfg.choice else "softmax")
    warnings = []
    if cfg.runs_dir and cfg.locked:
        locked = json.loads(Path(cfg.locked).read_text(encoding="utf-8"))
        predictor = Predictor.from_locked(cfg.runs_dir, locked, method, cfg.seed)
        bounds = locked["quality_bounds"]
        if locked.get("partial"):
            warnings.append("Cấu hình khoá chưa đủ mọi lượt train (partial).")
    else:
        if cfg.runs_dir:
            from src.checkpoints import load_model, run_name
            runs_cfg = json.loads((ROOT / "configs" / "runs.json").read_text(encoding="utf-8"))
            kind = "edl" if method == "edl" else "base"
            model = load_model(Path(cfg.runs_dir) / run_name(kind, cfg.seed, runs_cfg["lambda_max"]), "cpu")
        else:
            torch.manual_seed(0)
            model = CalibUNet(pretrained=False)
            warnings.append("MÔ HÌNH CHƯA TRAIN: kết quả vô nghĩa, chỉ để xem giao diện.")
        k = json.loads(spec.report_file.read_text(encoding="utf-8"))["K"]
        predictor = Predictor(model, method, tau=0.5, theta={b: 0.0 for b in BUDGETS}, k_floor=k, pad_size=spec.pad_size)
        print("Chưa có cấu hình khoá: tính ngưỡng tạm trên 40 ảnh Val và 60 ảnh Train...", flush=True)
        bounds = quick_calibrate(predictor, cfg.data, split_file=spec.split_file)["quality_bounds"]
        warnings.append("CHƯA KHOÁ CẤU HÌNH: τ, θ và ngưỡng chất lượng là tạm tính trên vài ảnh.")

    service = InspectionService(predictor, bounds, Store(cfg.db), Path(cfg.db).parent / "maps")
    banner = "\n\n".join(f"> ⚠ {w}" for w in warnings)  # dòng trống để mỗi cảnh báo là một khối riêng
    info = {"Bộ dữ liệu": spec.title, "Lượt train": cfg.runs_dir or "chưa có", "Cấu hình khoá": cfg.locked or "chưa có",
            "Nhật ký": cfg.db, "Mức shift": json.dumps(SHIFT_PARAMS)}
    build_app(service, cfg.data, split_file=spec.split_file, info=info, banner=banner).launch(server_name="127.0.0.1", server_port=cfg.port)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

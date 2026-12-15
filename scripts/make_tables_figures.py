"""Từ kết quả chấm Test và cấu hình đã khoá: Bảng 1-3, bảng sản phẩm, ba so sánh chính, hình.

    python scripts/make_tables_figures.py --results RESULTS_TEST --locked configs/locked_params.json --out OUT

Ghi vào OUT:
    numbers.json         mọi con số dùng trong báo cáo
    stats.json           ba so sánh chính: hiệu, khoảng tin cậy 95%, p, p sau Holm
    product_choice.json  phương pháp sản phẩm dùng, theo quy tắc khoá ở Mốc 3
    tables.md, tables.tex
    fig_budget.png/.pdf, fig_reliability.png/.pdf
Mọi số trong báo cáo phải lấy từ các file này.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.datasets import get_dataset  # noqa: E402
from src.decision import apply_product_rule  # noqa: E402
from src.metrics import LOGIT_MAX, auroc, average_precision, metrics_from_histogram  # noqa: E402
from src.quality import QUALITY_NAMES, check_quality  # noqa: E402
from src.shifts import CONDITIONS  # noqa: E402
from src.stats import holm, residual_rate, two_level_bootstrap  # noqa: E402

LABELS = {"softmax": "Softmax", "temperature_scaling": "Temperature Scaling", "mc_dropout": "MC-Dropout",
          "ensemble": "Deep Ensemble", "edl": "EDL"}
SCORE_LABELS = {"margin": "Margin", "qfr_entropy": "QFR entropy", "qfr_vacuity": "QFR vacuity"}
RQ1_METRICS = ("auprc", "image_ap", "ece", "ece_band", "brier", "nll")


def spearman(a, b) -> float:
    """Tương quan hạng Spearman, hạng trung bình cho các giá trị hoà."""
    def ranks(x):
        x = np.asarray(x, dtype=float)
        _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
        return (np.cumsum(counts) - (counts - 1) / 2)[inv]
    ra, rb = ranks(a), ranks(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def cond_name(shift, severity):
    return "clean" if shift == "clean" else f"{shift}:{severity}"


class Results:
    """CSV dạng dài -> mảng [điều kiện, ảnh] cho từng (phương pháp, seed)."""

    def __init__(self, folder):
        with open(Path(folder) / "results.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        present = {(r["shift"], int(r["severity"])) for r in rows}
        self.conditions = [cond_name(*c) for c in CONDITIONS if c in present]
        self.ids = sorted({r["image_id"] for r in rows})
        col, img = {c: i for i, c in enumerate(self.conditions)}, {x: i for i, x in enumerate(self.ids)}
        C, N = len(self.conditions), len(self.ids)
        self.y, self.area = np.zeros(N, bool), np.zeros(N)
        self.quality = np.full((C, N, len(QUALITY_NAMES)), np.nan)
        self.data = {}
        for r in rows:
            c, n = col[cond_name(r["shift"], int(r["severity"]))], img[r["image_id"]]
            self.y[n], self.area[n] = r["has_defect"] == "1", float(r["defect_area"])
            self.quality[c, n] = [float(r[q]) for q in QUALITY_NAMES]
            arrays = self.data.setdefault((r["method"], r["seed"]), {})
            for key in ("s", "s_ts", "u_qfr_entropy", "u_plm_entropy", "u_qfr_mi", "u_qfr_vacuity"):
                arrays.setdefault(key, np.full((C, N), np.nan))[c, n] = float(r[key])
        self.hist = np.load(Path(folder) / "histograms.npz")
        pix = Path(folder) / "edl_pixels.npz"
        self.pixels = np.load(pix) if pix.exists() else {}
        self.shift_conditions = [c for c in self.conditions if c != "clean"]

    def seeds(self, method):
        return sorted(s for m, s in self.data if m == method)


def score(res, method, seed, name, tau):
    s = res.data[(method, seed)]["s"]
    return -np.abs(s - tau) if name == "margin" else res.data[(method, seed)][f"u_{name}"]


def mean_std(values):
    v = np.asarray([x for x in values if not math.isnan(x)], dtype=float)
    return [float(v.mean()) if len(v) else math.nan, float(v.std()) if len(v) > 1 else 0.0, int(len(v))]


# ======================================================================
# Các bảng
# ======================================================================

def rq1(res, locked):
    out = {}
    clean = res.conditions.index("clean")
    for method in ("softmax", "temperature_scaling", "mc_dropout", "ensemble", "edl"):
        source = "softmax" if method == "temperature_scaling" else method
        per_seed = []
        for seed in res.seeds(source):
            T = locked["T"].get(seed, 1.0) if method == "temperature_scaling" else 1.0
            h = lambda part: torch.as_tensor(res.hist[f"{source}|{seed}|clean|0|{part}"])  # noqa: E731
            whole, band = metrics_from_histogram(h("all"), temperature=T), metrics_from_histogram(h("band"), temperature=T)
            s = res.data[(source, seed)]["s_ts" if method == "temperature_scaling" else "s"][clean]
            per_seed.append({"auprc": whole["auprc"], "image_ap": average_precision(res.y, s) if not np.isnan(s).any()
                             else math.nan, "ece": whole["ece"], "ece_band": band["ece"],
                             "brier": whole["brier"], "nll": whole["nll"]})
        out[method] = {m: mean_std([p[m] for p in per_seed]) for m in RQ1_METRICS}
    return out


def comparison_rows(res, locked, comp, budget):
    """Tỷ lệ lọt của hai vế theo từng điều kiện, trung bình trên seed; kèm PASS và FP."""
    a, b, src = comp["a"], comp["b"], comp["pass_from"]
    seeds = [s for s in res.seeds(src) if (a["method"], s) in res.data and (b["method"], s) in res.data]
    out = {}
    for c, cond in enumerate(res.conditions):
        vals = []
        for seed in seeds:
            tau = locked["tau"][src][seed]
            passed = res.data[(src, seed)]["s"][c] < tau
            ua = score(res, a["method"], seed, a["score"], locked["tau"][a["method"]][seed])[c]
            ub = score(res, b["method"], seed, b["score"], locked["tau"][b["method"]][seed])[c]
            small = res.y & (res.area < locked["K"])
            vals.append({"rate_a": residual_rate(res.y, passed, ua, budget), "rate_b": residual_rate(res.y, passed, ub, budget),
                         "small_rate_a": residual_rate(small, passed, ua, budget),
                         "small_rate_b": residual_rate(small, passed, ub, budget),
                         "pass_count": float(passed.sum()), "fp_count": float((~res.y & ~passed).sum()),
                         "fn_in_pass": float((res.y & passed).sum()), "fpr": float((~res.y & ~passed).sum() / max((~res.y).sum(), 1))})
        out[cond] = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]} if vals else {}
    groups = {"shift_mean": res.shift_conditions,
              **{t: [c for c in res.shift_conditions if c.startswith(t + ":")] for t in {c.split(":")[0] for c in res.shift_conditions}}}
    for name, conds in groups.items():
        if conds and all(out.get(c) for c in conds):
            out[name] = {k: float(np.mean([out[c][k] for c in conds])) for k in out[conds[0]]}
    return out, seeds


def rq3_extra(res, locked):
    """Spearman giữa vacuity và entropy trên mẫu pixel; failure AUROC cấp pixel và cấp ảnh."""
    by_cond = {}
    for c, cond in enumerate(res.conditions):
        shift, _, sev = cond.partition(":")
        vals = []
        for seed in res.seeds("edl"):
            key = f"edl|{seed}|{shift}|{sev or 0}"
            if f"{key}|vacuity" not in res.pixels:
                continue
            vac, ent, wrong = (res.pixels[f"{key}|{n}"] for n in ("vacuity", "entropy", "wrong"))
            passed = res.data[("edl", seed)]["s"][c] < locked["tau"]["edl"][seed]
            fn = (res.y & passed)[passed]
            vals.append({"spearman": spearman(vac, ent),
                         "pixel_auroc_vacuity": auroc(wrong > 0.5, vac), "pixel_auroc_entropy": auroc(wrong > 0.5, ent),
                         "image_auroc_vacuity": auroc(fn, res.data[("edl", seed)]["u_qfr_vacuity"][c][passed]),
                         "image_auroc_entropy": auroc(fn, res.data[("edl", seed)]["u_qfr_entropy"][c][passed])})
        if vals:
            by_cond[cond] = {k: float(np.nanmean([v[k] for v in vals])) if not all(math.isnan(v[k]) for v in vals)
                             else math.nan for k in vals[0]}
    shifts = [c for c in res.shift_conditions if c in by_cond]
    if shifts:
        by_cond["shift_mean"] = {k: float(np.nanmean([by_cond[c][k] for c in shifts])) for k in by_cond[shifts[0]]}
    return by_cond


def primary_stats(res, locked, n_boot):
    out = []
    budget = locked.get("primary_budget", 0.10)
    conds = [res.conditions.index(c) for c in res.shift_conditions]
    for comp in locked["primary_comparisons"]:
        a, b, src = comp["a"], comp["b"], comp["pass_from"]
        seeds = [s for s in res.seeds(src) if (a["method"], s) in res.data and (b["method"], s) in res.data]
        if not seeds or not conds:
            out.append({"name": comp["name"], "diff": math.nan, "lo": math.nan, "hi": math.nan, "p": 1.0, "seeds": seeds})
            continue
        stack = lambda f: np.stack([f(s)[conds] for s in seeds])  # noqa: E731
        passed = stack(lambda s: res.data[(src, s)]["s"] < locked["tau"][src][s])
        ua = stack(lambda s: score(res, a["method"], s, a["score"], locked["tau"][a["method"]][s]))
        ub = stack(lambda s: score(res, b["method"], s, b["score"], locked["tau"][b["method"]][s]))
        out.append({"name": comp["name"], "seeds": seeds,
                    **two_level_bootstrap(ua, ub, passed, res.y, budget, n_boot=n_boot)})
    for c, p in zip(out, holm([c["p"] for c in out])):
        c["p_holm"] = p
    return out


def product_table(res, locked, budget="0.1"):
    """Quy tắc của sản phẩm áp lên Test: ngưỡng cố định theta, ảnh bất thường cũng vào REVIEW."""
    abnormal = np.array([[bool(check_quality(dict(zip(QUALITY_NAMES, q)), locked["quality_bounds"])) for q in row]
                         for row in res.quality])
    out = {}
    for method, seeds_theta in locked["theta"].items():
        name = {"softmax": "margin", "mc_dropout": "qfr_entropy", "edl": "qfr_vacuity"}[method]
        rows = {}
        for c, cond in enumerate(res.conditions):
            vals = []
            for seed in res.seeds(method):
                tau, theta = locked["tau"][method][seed], seeds_theta[seed][budget]
                passed = res.data[(method, seed)]["s"][c] < tau
                review = passed & ((score(res, method, seed, name, tau)[c] >= theta) | abnormal[c])
                vals.append({"review_rate": float(review.mean()), "fail_rate": float((~passed).mean()),
                             "residual_rate": float((res.y & passed & ~review).sum() / max(res.y.sum(), 1)),
                             "abnormal_rate": float(abnormal[c].mean())})
            if vals:
                rows[cond] = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
        out[method] = rows
    return out


# ======================================================================
# Xuất bảng và hình
# ======================================================================

def pct(x):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}"


def num(x, d=3):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def render(tables, fmt):
    lines = []
    for title, header, rows in tables:
        if fmt == "md":
            lines += [f"### {title}", "", "| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
            lines += ["| " + " | ".join(r) + " |" for r in rows] + [""]
        else:
            lines += [f"% {title}", "\\begin{tabular}{" + "l" + "r" * (len(header) - 1) + "}", "\\toprule",
                      " & ".join(header) + " \\\\", "\\midrule"]
            lines += [" & ".join(r).replace("%", "\\%").replace("±", "$\\pm$") + " \\\\" for r in rows]
            lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def build_tables(numbers, stats):
    cell = lambda v: "—" if math.isnan(v[0]) else f"{num(v[0])} ± {num(v[1])}"  # noqa: E731
    t1 = [(LABELS[m], *[cell(numbers["rq1"][m][k]) for k in RQ1_METRICS]) for m in numbers["rq1"]]
    t2 = []
    for name in ("mc_vs_margin", "vacuity_vs_margin"):
        for cond, v in numbers["rq2"][name].items():
            if ":" not in cond and v:
                t2.append((name, cond, pct(v["rate_b"]), pct(v["rate_a"]), num(v["pass_count"], 0), num(v["fp_count"], 0), pct(v["fpr"])))
    r3 = numbers["rq3"]
    t3 = [(cond, pct(numbers["rq2"]["vacuity_vs_entropy"].get(cond, {}).get("rate_a")),
           pct(numbers["rq2"]["vacuity_vs_entropy"].get(cond, {}).get("rate_b")), num(v["spearman"]),
           num(v["pixel_auroc_vacuity"]), num(v["pixel_auroc_entropy"]), num(v["image_auroc_vacuity"]), num(v["image_auroc_entropy"]))
          for cond, v in r3.items() if ":" not in cond]
    t4 = [(LABELS[m], cond, pct(v["review_rate"]), pct(v["fail_rate"]), pct(v["residual_rate"]), pct(v["abnormal_rate"]))
          for m, rows in numbers["product"].items() for cond, v in rows.items()]
    ts = [(c["name"], f"{100 * c['diff']:+.2f}", f"[{100 * c['lo']:+.2f}, {100 * c['hi']:+.2f}]", num(c["p"]), num(c["p_holm"]))
          for c in stats]
    return [
        ("Bảng 1 (RQ1): ảnh sạch, trung bình ± độ lệch chuẩn trên seed",
         ["Phương pháp", "AUPRC", "Image-AP", "ECE", "ECE-Band", "Brier", "NLL"], t1),
        ("Bảng 2 (RQ2): tỷ lệ lỗi còn lọt (%) ở ngân sách 10%, chuyển trong nhóm PASS",
         ["So sánh", "Điều kiện", "Margin", "Độ bất định", "PASS", "FP", "FPR (%)"], t2),
        ("Bảng 3 (RQ3): EDL, vacuity so với entropy",
         ["Điều kiện", "Lọt vacuity (%)", "Lọt entropy (%)", "Spearman", "AUROC pixel vac.", "AUROC pixel ent.",
          "AUROC ảnh vac.", "AUROC ảnh ent."], t3),
        ("Bảng 4 (sản phẩm): ngưỡng cố định θ (r = 10%) trên Test",
         ["Phương pháp", "Điều kiện", "REVIEW (%)", "FAIL (%)", "Lọt (%)", "Ảnh bất thường (%)"], t4),
        ("Ba so sánh chính trên 12 điều kiện shift: hiệu tỷ lệ lọt (điểm %), a trừ b",
         ["So sánh", "Hiệu", "KTC 95%", "p", "p (Holm)"], ts),
    ]


def plot_budget(res, locked, path):
    budgets = np.linspace(0, 0.3, 31)
    fig, ax = plt.subplots(figsize=(5, 3.4))
    conds = [res.conditions.index(c) for c in (res.shift_conditions or ["clean"])]
    for comp, style in zip(locked["primary_comparisons"][:2], ("-", "--")):
        for side in ("b", "a"):
            spec, src = comp[side], comp["pass_from"]
            seeds = [s for s in res.seeds(src) if (spec["method"], s) in res.data]
            if not seeds:
                continue
            curve = [np.mean([residual_rate(res.y, res.data[(src, s)]["s"][c] < locked["tau"][src][s],
                                            score(res, spec["method"], s, spec["score"], locked["tau"][spec["method"]][s])[c], b)
                              for s in seeds for c in conds]) for b in budgets]
            ax.plot(100 * budgets, 100 * np.array(curve), style,
                    label=f"{LABELS[spec['method']]}: {SCORE_LABELS[spec['score']]} (PASS của {LABELS[src]})")
    ax.set_xlabel("Ngân sách người kiểm (% số ảnh)")
    ax.set_ylabel("Lỗi còn lọt (%)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200)
    plt.close(fig)


def plot_reliability(res, locked, path, n_bins=15):
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.plot([0, 1], [0, 1], color="gray", lw=0.8)
    for method in ("softmax", "temperature_scaling", "mc_dropout", "ensemble", "edl"):
        source = "softmax" if method == "temperature_scaling" else method
        seeds = res.seeds(source)
        if not seeds:
            continue
        hist = sum(res.hist[f"{source}|{s}|clean|0|all"] for s in seeds).astype(float)
        T = float(np.mean([locked["T"].get(s, 1.0) for s in seeds])) if method == "temperature_scaling" else 1.0
        centers = ((np.arange(hist.shape[1]) + 0.5) / hist.shape[1] * 2 * LOGIT_MAX - LOGIT_MAX) / T
        p = 1 / (1 + np.exp(-centers))
        b = np.minimum((p * n_bins).astype(int), n_bins - 1)
        total = np.bincount(b, weights=hist.sum(0), minlength=n_bins)
        conf = np.bincount(b, weights=hist.sum(0) * p, minlength=n_bins)
        acc = np.bincount(b, weights=hist[1], minlength=n_bins)
        keep = total > 0
        ax.plot(conf[keep] / total[keep], acc[keep] / total[keep], "o-", ms=3, label=LABELS[method])
    ax.set_xlabel("Xác suất lỗi dự đoán")
    ax.set_ylabel("Tỷ lệ pixel lỗi thật")
    ax.legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200)
    plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", required=True)
    parser.add_argument("--locked", default=str(ROOT / "configs" / "locked_params.json"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--n-boot", type=int)
    cfg = parser.parse_args(argv)
    locked = json.loads(Path(cfg.locked).read_text(encoding="utf-8"))
    res = Results(cfg.results)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)

    budget = locked.get("primary_budget", 0.10)
    rq2, seeds_used = {}, {}
    for comp in locked["primary_comparisons"]:
        rq2[comp["name"]], seeds_used[comp["name"]] = comparison_rows(res, locked, comp, budget)
    numbers = {"dataset": locked.get("dataset", "ksdd2"), "partial": locked.get("partial", False), "n_images": len(res.ids), "n_defect": int(res.y.sum()),
               "conditions": res.conditions, "seeds": seeds_used, "rq1": rq1(res, locked), "rq2": rq2,
               "rq3": rq3_extra(res, locked), "product": product_table(res, locked)}
    stats = primary_stats(res, locked, cfg.n_boot or locked.get("n_boot", 2000))
    choice = apply_product_rule({c["name"]: (c["diff"], c["p_holm"]) for c in stats}, locked["product_rule"]["alpha"])

    dump = lambda name, obj: (out / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")  # noqa: E731
    dump("numbers.json", numbers)
    dump("stats.json", stats)
    dump("product_choice.json", choice)
    tables = build_tables(numbers, stats)
    title = f"# Kết quả trên {get_dataset(locked.get('dataset', 'ksdd2')).title}\n\n"
    note = title + ("**PARTIAL: cấu hình chưa đủ mọi lượt train. Không dùng các số này trong báo cáo.**\n\n"
                    if numbers["partial"] else "")
    (out / "tables.md").write_text(note + render(tables, "md"), encoding="utf-8")
    (out / "tables.tex").write_text(("% PARTIAL\n" if numbers["partial"] else "") + render(tables, "tex"), encoding="utf-8")
    plot_budget(res, locked, out / "fig_budget")
    plot_reliability(res, locked, out / "fig_reliability")
    print(f"Đã ghi bảng, hình và số liệu vào {out}")
    print(f"Sản phẩm dùng: {choice['method']} / {choice['score']} ({choice['reason']})")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())

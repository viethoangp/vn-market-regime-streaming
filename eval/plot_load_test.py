"""Vẽ biểu đồ load test cho báo cáo từ eval/load_test.csv (các lượt hợp lệ, complete = True).

Ra 4 file PNG trong eval/figures/:
  load_latency.png     độ trễ p50/p95 theo mức tải (1x, 10x, 100x): gán nhãn tin, feature tin, nhánh giá
  load_throughput.png  tốc độ tin vào so với thông lượng xử lý theo mức tải
  load_scaling.png     cùng tải 10x: 1 worker × 2 luồng, 1 worker × 4 luồng (scale-up), 2 worker × 2 luồng (scale-out)
  load_workers.png     1 so với 2 worker gán nhãn tin ở tải 10x và 100x
  load_forecast.png    forecast embedded trong Spark so với gọi API (tải 10x)

Chạy:
    .venv/bin/python -m eval.plot_load_test [--csv eval/load_test.csv] [--out eval/figures]
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LOADS = ["1x", "10x", "100x"]
BASE = "p1t2-api-r2"                 # cấu hình chuẩn: 1 partition, 2 luồng ONNX, forecast qua API
SCALING = {"1 worker\n× 2 luồng": "lt-10x-p1t2-api-r2", "1 worker\n× 4 luồng": "lt-10x-p1t4-api-r2",
           "2 worker\n× 2 luồng": "lt-10x-p2t2-api-r2"}
WORKER_LOADS = ["10x", "100x"]
FORECAST = {"Served (API)": "lt-10x-p1t2-api-r2", "Embedded (Spark)": "lt-10x-p1t2-embedded-r2"}

# Bảng màu tham chiếu (slot 1, 2 của bảng categorical) + mực chữ và lưới.
P50, P95 = "#257de0", "#f47230"
REF = "#9c9c9c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlesize": 11, "axes.titlecolor": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def fmt(v: float) -> str:
    return f"{v:,.0f}".replace(",", ".") if v >= 100 else f"{v:.1f}".replace(".", ",") if v >= 10 \
        else f"{v:.2f}".rstrip("0").rstrip(".").replace(".", ",")


def bars(ax, cats, series, log=False):
    """Cột nhóm; series = [(tên, màu, giá trị theo cats)]. Ghi số trên mỗi cột."""
    n, w = len(series), 0.8 / len(series)
    for i, (name, color, vals) in enumerate(series):
        xs = [j + (i - (n - 1) / 2) * w for j in range(len(cats))]
        rects = ax.bar(xs, vals, w * 0.92, color=color, label=name, edgecolor="white", linewidth=1)
        for r, v in zip(rects, vals):
            ax.annotate(fmt(v), (r.get_x() + r.get_width() / 2, r.get_height()), xytext=(0, 2),
                        textcoords="offset points", ha="center", va="bottom", fontsize=8.5, color=TEXT)
    ax.set_xticks(range(len(cats)), cats)
    ax.tick_params(axis="x", length=0)
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    ax.margins(y=0.15)


def load_runs(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["complete"].astype(str) == "True"]
    return df.drop_duplicates("name", keep="last").set_index("name")


def fig_latency(df, out):
    rows = df.loc[[f"lt-{x}-{BASE}" for x in LOADS]]
    rate = [f"{x}\n({fmt(r)} tin/s)" for x, r in zip(LOADS, rows["news_rate_in"])]
    panels = [("Gán nhãn tin (vào Kafka → ghi nhãn)", "enrich_lat"),
              ("Feature tin (đóng phiên → feature)", "news_feat_e2e"),
              ("Nhánh giá (đóng phiên → dự báo)", "market_e2e")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, (title, col) in zip(axes, panels):
        bars(ax, rate, [("p50", P50, rows[f"{col}_p50_s"]), ("p95", P95, rows[f"{col}_p95_s"])])
        ax.set_title(title, loc="left")
        ax.set_ylabel("giây")
    axes[0].legend(loc="upper left")
    fig.suptitle("Độ trễ theo mức tải: 1 worker gán nhãn tin, 2 luồng ONNX, 10 phiên, 1.679 tin",
                 x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.text(0.01, -0.04, "Mức tải: 1x = 60 giây mỗi phiên (≈ 2,8 tin/s), 10x và 100x nhanh gấp 10 và 100 lần. "
             "Nhánh giá có thang riêng: không bị nhánh tin kéo chậm.", fontsize=8.5, color=TEXT2)
    fig.tight_layout()
    fig.savefig(out / "load_latency.png")
    plt.close(fig)


def fig_throughput(df, out):
    rows = df.loc[[f"lt-{x}-{BASE}" for x in LOADS]]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    bars(ax, LOADS, [("Tốc độ tin vào", REF, rows["news_rate_in"]),
                     ("Thông lượng gán nhãn", P50, rows["news_throughput"])], log=True)
    ax.set_ylabel("tin/giây (thang log)")
    ax.legend(loc="upper left")
    ax.set_title("Thông lượng gán nhãn tin theo mức tải (1 worker, 2 luồng)", loc="left")
    fig.text(0.01, -0.03, "Từ 10x trở lên tin vào nhanh hơn khả năng xử lý: thông lượng chững ở khoảng 5,5–5,8 tin/s.",
             fontsize=8.5, color=TEXT2)
    fig.tight_layout()
    fig.savefig(out / "load_throughput.png")
    plt.close(fig)


def fig_scaling(df, out):
    rows = df.loc[list(SCALING.values())]
    cats = list(SCALING)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9))
    bars(axes[0], cats, [("thông lượng", P50, rows["news_throughput"])])
    axes[0].set_title("Thông lượng (tin/s)", loc="left")
    bars(axes[1], cats, [("ms/bài", P50, rows["enrich_ms_per_article_median"])])
    axes[1].set_title("Gán nhãn một bài (ms, trung vị)", loc="left")
    bars(axes[2], cats, [("p50", P50, rows["enrich_lat_p50_s"]), ("p95", P95, rows["enrich_lat_p95_s"])])
    axes[2].set_title("Độ trễ gán nhãn (giây)", loc="left")
    axes[2].legend(loc="upper right")
    fig.suptitle("Scale-up (thêm luồng) và scale-out (thêm worker), tải 10x (27,8 tin/s vào)", x=0.01, ha="left",
                 fontsize=12, color=TEXT)
    fig.text(0.01, -0.05, "Cả 3 cấu hình chạy trên cùng một máy 8 nhân. 2 worker × 2 luồng dùng cùng 4 luồng như "
             "1 worker × 4 luồng: mỗi bài chậm hơn vì hai worker tranh CPU, nhưng tổng thông lượng gần bằng.",
             fontsize=8.5, color=TEXT2)
    fig.tight_layout()
    fig.savefig(out / "load_scaling.png")
    plt.close(fig)


def fig_workers(df, out):
    one = df.loc[[f"lt-{x}-{BASE}" for x in WORKER_LOADS]]
    two = df.loc[[f"lt-{x}-p2t2-api-r2" for x in WORKER_LOADS]]
    cats = [f"{x}\n({fmt(r)} tin/s)" for x, r in zip(WORKER_LOADS, one["news_rate_in"])]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    bars(axes[0], cats, [("1 worker", P50, one["news_throughput"]), ("2 worker", P95, two["news_throughput"])])
    axes[0].set_title("Thông lượng gán nhãn (tin/s)", loc="left")
    axes[0].legend(loc="upper left")
    bars(axes[1], cats, [("1 worker", P50, one["enrich_lat_p50_s"]), ("2 worker", P95, two["enrich_lat_p50_s"])])
    axes[1].set_title("Độ trễ gán nhãn p50 (giây)", loc="left")
    fig.suptitle("1 so với 2 worker gán nhãn tin (mỗi worker 2 luồng ONNX)", x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.text(0.01, -0.05, "Tin được chia vào 2 partition Kafka, mỗi worker xử lý một partition và nạp model riêng.",
             fontsize=8.5, color=TEXT2)
    fig.tight_layout()
    fig.savefig(out / "load_workers.png")
    plt.close(fig)


def fig_forecast(df, out):
    rows = df.loc[list(FORECAST.values())]
    cats = list(FORECAST)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    bars(axes[0], cats, [("p50", P50, rows["forecast_call_ms_p50"]), ("p95", P95, rows["forecast_call_ms_p95"])],
         log=True)
    axes[0].set_title("Thời gian một lần dự báo (ms, thang log)", loc="left")
    axes[0].legend(loc="upper left")
    bars(axes[1], cats, [("p50", P50, rows["model_ms_p50"])])
    axes[1].set_title("Riêng suy luận LightGBM (ms, p50)", loc="left")
    fig.suptitle("Forecast embedded trong Spark so với served qua FastAPI (tải 10x)", x=0.01, ha="left",
                 fontsize=12, color=TEXT)
    fig.text(0.01, -0.04, "Embedded suy luận nhanh hơn nhưng mỗi lần dự báo phải chạy một Spark job (mapInPandas) "
             "cho 1 dòng/phiên, nên tổng thời gian lớn hơn.", fontsize=8.5, color=TEXT2)
    fig.tight_layout()
    fig.savefig(out / "load_forecast.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--csv", type=Path, default=ROOT / "eval" / "load_test.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "eval" / "figures")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    df = load_runs(args.csv)
    for f in (fig_latency, fig_throughput, fig_scaling, fig_workers, fig_forecast):
        f(df, args.out)
    print("đã ghi", *sorted(p.name for p in args.out.glob("load_*.png")))


if __name__ == "__main__":
    main()

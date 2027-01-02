"""Generate publication-grade 300 DPI Matplotlib charts from real benchmark_results.json."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_JSON = Path(__file__).resolve().parent / "results" / "benchmark_results.json"
OUT_DIR = Path(r"E:\2027\In Class\HTTM\images")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Match report serif typography & palette (Times New Roman / Georgia, Deep Blue, Teal, Amber, Slate)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Georgia", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.2,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.9,
    "grid.color": "#CBD5E1",
    "grid.linestyle": "--",
    "grid.alpha": 0.65,
})

NAVY = "#1B4F72"
TEAL = "#0F766E"
AMBER = "#B45309"
SLATE = "#64748B"
RED_ACC = "#B91C1C"
LIGHT_BLUE = "#3B82F6"


def vn_num(val: float, decimals: int = 4) -> str:
    return f"{val:.{decimals}f}".replace(".", ",")


def vn_int(val: int) -> str:
    return f"{int(val):,}".replace(",", ".")


def load_data() -> dict:
    return json.loads(RESULTS_JSON.read_text(encoding="utf-8"))


def plot_fig_5_2_model_comparison(data: dict) -> None:
    """2-panel model comparison: (a) Full Test Cohort (incl. Cold-Start), (b) Warm Users NDCG vs Coverage."""
    exp = data["exp1_exp2_main_and_subgroups"]
    m_all = exp["metrics_all"]
    m_warm = exp["metrics_warm"]

    model_keys = [
        ("Popularity", "Phổ biến\n(Bayes)"),
        ("Content-Based (TF-IDF)", "Lọc nội dung\n(TF-IDF)"),
        ("CF (Item-kNN)", "Lọc cộng tác\n(Item-kNN)"),
        ("CF (Implicit ALS)", "Lọc cộng tác\n(Implicit ALS)"),
        ("Hybrid (tau=3)", "Lai mặc định\n($\\tau=3$)"),
        ("Hybrid (tau=1)", "Lai tinh chỉnh\n($\\tau=1$)"),
    ]
    labels = [lbl for _, lbl in model_keys]
    x = np.arange(len(model_keys))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), constrained_layout=True)

    # Panel (a): Full Test Set (All Users, including Cold-Start)
    ndcg_all = [m_all[k]["ndcg_at_10"] for k, _ in model_keys]
    rec_all = [m_all[k]["recall_at_10"] for k, _ in model_keys]
    w = 0.36
    b1 = ax1.bar(x - w / 2, ndcg_all, width=w, color=NAVY, edgecolor="#0F172A", linewidth=0.6, label="NDCG@10")
    b2 = ax1.bar(x + w / 2, rec_all, width=w, color=TEAL, edgecolor="#0F172A", linewidth=0.6, label="Recall@10")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                vn_num(h, 4),
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.0,
                color="#1E293B",
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylabel("Giá trị độ đo")
    ax1.set_ylim(0, max(rec_all) * 1.25)
    ax1.set_title("(a) Toàn bộ tập kiểm thử (gồm học viên Cold-Start)")
    ax1.grid(axis="y")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper left")

    # Panel (b): Warm Users (NDCG@10 bars + Catalog Coverage@10 line on twin axis)
    ndcg_warm = [m_warm[k]["ndcg_at_10"] for k, _ in model_keys]
    cov_warm = [m_warm[k]["catalog_coverage_at_10"] * 100.0 for k, _ in model_keys]
    bar_colors = [SLATE, "#2E86AB", "#7C8FA6", NAVY, TEAL, AMBER]
    bars_w = ax2.bar(x, ndcg_warm, width=0.52, color=bar_colors, edgecolor="#0F172A", linewidth=0.6, label="NDCG@10 (trục trái)")
    for bar in bars_w:
        h = bar.get_height()
        ax2.annotate(
            vn_num(h, 4),
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#1E293B",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylabel("NDCG@10 (nhóm $n_u \\geq 1$)", color=NAVY)
    ax2.set_ylim(0, max(ndcg_warm) * 1.32)
    ax2.grid(axis="y")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)

    ax2_r = ax2.twinx()
    ax2_r.plot(x, cov_warm, color=RED_ACC, marker="D", linewidth=2.0, markersize=6, label="Catalog Coverage@10 (%, trục phải)")
    for xi, cv in zip(x, cov_warm):
        offset_y = 9 if cv >= 88 else (10 if cv < 20 else -17)
        ax2_r.annotate(
            f"{vn_num(cv, 1)}%",
            xy=(xi, cv),
            xytext=(0, offset_y),
            textcoords="offset points",
            ha="center",
            fontsize=8.3,
            color=RED_ACC,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.9),
        )
    ax2_r.set_ylabel("Catalog Coverage@10 (%)", color=RED_ACC)
    ax2_r.set_ylim(0, 118)
    ax2_r.spines["top"].set_visible(False)
    ax2.set_title("(b) Nhóm học viên có lịch sử ($n_u \\geq 1$): NDCG@10 vs. Độ bao phủ")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="lower center", bbox_to_anchor=(0.45, 0.02), fontsize=8.0)

    fig.savefig(OUT_DIR / "fig_5_2_model_comparison.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig_5_3_subgroup_analysis(data: dict) -> None:
    """2-panel Subgroup Error Analysis: (a) By User Interaction Depth n_u, (b) Item Cold-Start vs Warm Items."""
    exp = data["exp1_exp2_main_and_subgroups"]
    sub_d = exp["subgroup_by_depth"]
    sub_i = exp["subgroup_item_cold_start"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), constrained_layout=True)

    # Panel (a): By learner depth n_u
    bucket_keys = [
        ("Cold-Start (n_u=0)", "Cold-Start\n($n_u = 0$)"),
        ("Ít lịch sử (n_u=1)", "Ít lịch sử\n($n_u = 1$)"),
        ("Trung bình (n_u=2..3)", "Trung bình\n($2 \\leq n_u \\leq 3$)"),
        ("Nhiều lịch sử (n_u>=4)", "Nhiều lịch sử\n($n_u \\geq 4$)"),
    ]
    x = np.arange(len(bucket_keys))
    series = [
        ("Popularity", "Phổ biến (Bayes)", SLATE, "--", "s"),
        ("Content-Based (TF-IDF)", "Lọc nội dung (TF-IDF)", TEAL, "-.", "^"),
        ("CF (Implicit ALS)", "Lọc cộng tác (ALS)", NAVY, ":", "o"),
        ("Hybrid (tau=1)", "Gợi ý lai ($\\tau=1$)", AMBER, "-", "D"),
    ]
    for mkey, mlbl, col, ls, mk in series:
        vals = [sub_d[bk]["models"][mkey]["ndcg_at_10"] for bk, _ in bucket_keys]
        ax1.plot(x, vals, label=mlbl, color=col, linestyle=ls, marker=mk, linewidth=2.1, markersize=6.5)
        if mkey == "Hybrid (tau=1)":
            for xi, v in zip(x, vals):
                ax1.annotate(vn_num(v, 4), xy=(xi, v), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold", color=AMBER)

    xlabels = [f"{lbl}\n(n={vn_int(sub_d[bk]['n_users'])})" for bk, lbl in bucket_keys]
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels, fontsize=8.5)
    ax1.set_ylabel("NDCG@10")
    ax1.set_ylim(0, max(sub_d[bk]["models"]["Hybrid (tau=1)"]["ndcg_at_10"] for bk, _ in bucket_keys) * 1.28)
    ax1.set_title("(a) Phân tích theo độ sâu lịch sử học viên ($n_u$)")
    ax1.grid(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper left", fontsize=8.4)

    # Panel (b): Item Cold-Start vs Warm Items Recall@10
    m_list = [
        ("Popularity", "Phổ biến"),
        ("Content-Based (TF-IDF)", "TF-IDF"),
        ("CF (Implicit ALS)", "Implicit ALS"),
        ("Hybrid (tau=3)", "Lai ($\\tau=3$)"),
        ("Hybrid (tau=1)", "Lai ($\\tau=1$)"),
    ]
    x2 = np.arange(len(m_list))
    cold_r = [sub_i[k]["cold_item_recall_at_10"] * 100.0 for k, _ in m_list]
    warm_r = [sub_i[k]["warm_item_recall_at_10"] * 100.0 for k, _ in m_list]
    w = 0.36
    b_c = ax2.bar(x2 - w / 2, cold_r, width=w, color=AMBER, edgecolor="#0F172A", linewidth=0.6, label="Khóa học mới ($i \\notin I_{\\mathrm{CF}}$, Item Cold-Start)")
    b_w = ax2.bar(x2 + w / 2, warm_r, width=w, color=NAVY, edgecolor="#0F172A", linewidth=0.6, label="Khóa học đã có lịch sử ($i \\in I_{\\mathrm{CF}}$)")
    for bars in (b_c, b_w):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(f"{vn_num(h, 1)}%", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.2, color="#1E293B")

    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in m_list], fontsize=8.8)
    ax2.set_ylabel("Tỷ lệ tìm trúng trong Top-10 (%)")
    ax2.set_ylim(0, max(max(cold_r), max(warm_r)) * 1.28)
    ax2.set_title("(b) Khả năng khám phá khóa học mới (Item Cold-Start)")
    ax2.grid(axis="y")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper left", fontsize=8.2)

    fig.savefig(OUT_DIR / "fig_5_3_subgroup_analysis.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig_5_4_longitudinal(data: dict) -> None:
    """Longitudinal Incremental Retraining (Data hiện tại + Data tương lai: T1 -> T4)."""
    stages = data["exp3_longitudinal_retraining"]
    x = np.arange(len(stages))
    xlabels = [
        f"{s['stage']} ({s['train_fraction_pct']}%)\n{vn_int(s['train_interactions'])} lượt\n(đến {s['cutoff_date'][:7]})"
        for s in stages
    ]

    hyb_ndcg = [s["hybrid_tau1_all_ndcg10"] for s in stages]
    hyb_rec = [s["hybrid_tau1_all_recall10"] for s in stages]
    pop_ndcg = [s["pop_all_ndcg10"] for s in stages]
    warm_pct = [s["test_warm_ratio_pct"] for s in stages]

    fig, ax1 = plt.subplots(figsize=(9.6, 4.6), constrained_layout=True)

    l1 = ax1.plot(x, hyb_ndcg, color=NAVY, marker="o", linewidth=2.4, markersize=7.5, label="Hybrid ($\\tau=1$) — NDCG@10 (trục trái)")
    l2 = ax1.plot(x, hyb_rec, color=TEAL, marker="s", linewidth=2.4, markersize=7.0, label="Hybrid ($\\tau=1$) — Recall@10 (trục trái)")
    l3 = ax1.plot(x, pop_ndcg, color=SLATE, marker="^", linestyle="--", linewidth=1.8, markersize=6.5, label="Đường cơ sở Phổ biến — NDCG@10 (trục trái)")

    for xi, v1, v2, vp in zip(x, hyb_ndcg, hyb_rec, pop_ndcg):
        # Recall@10 always cleanly above its top curve
        ax1.annotate(
            vn_num(v2, 4), xy=(xi, v2), xytext=(0, 8), textcoords="offset points",
            ha="center", fontsize=8.5, fontweight="bold", color=TEAL,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82),
        )
        # Separate Hybrid NDCG and Popularity NDCG cleanly (cross between T3 and T4)
        if xi < 3:
            ax1.annotate(
                vn_num(vp, 4), xy=(xi, vp), xytext=(0, 8), textcoords="offset points",
                ha="center", fontsize=8.0, color=SLATE,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82),
            )
            ax1.annotate(
                vn_num(v1, 4), xy=(xi, v1), xytext=(0, -15), textcoords="offset points",
                ha="center", fontsize=8.4, fontweight="bold", color=NAVY,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85),
            )
        else:
            ax1.annotate(
                vn_num(v1, 4), xy=(xi, v1), xytext=(0, 8), textcoords="offset points",
                ha="center", fontsize=8.5, fontweight="bold", color=NAVY,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85),
            )
            ax1.annotate(
                vn_num(vp, 4), xy=(xi, vp), xytext=(0, -14), textcoords="offset points",
                ha="center", fontsize=8.0, color=SLATE,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82),
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels, fontsize=8.8)
    ax1.set_ylabel("Độ chính xác xếp hạng trên tập tương lai (> 07/2020)")
    ax1.set_ylim(0.035, max(hyb_rec) * 1.24)
    ax1.grid(True)
    ax1.spines["top"].set_visible(False)

    ax2 = ax1.twinx()
    bars = ax2.bar(x, warm_pct, width=0.42, color=AMBER, alpha=0.17, edgecolor=AMBER, linewidth=1.0, label="Tỷ lệ học viên thoát Cold-Start (%, trục phải)")
    for xi, wp in zip(x, warm_pct):
        ax2.annotate(
            f"Warm: {vn_num(wp, 1)}%",
            xy=(xi, 2.8),
            ha="center",
            va="bottom",
            fontsize=8.3,
            color=AMBER,
            fontweight="bold",
        )
    ax2.set_ylabel("Tỷ lệ học viên đã có lịch sử (%)", color=AMBER)
    ax2.set_ylim(0, 96)
    ax2.spines["top"].set_visible(False)

    ax1.set_title("Cải thiện chất lượng gợi ý khi tích lũy dữ liệu qua các chu kỳ tái huấn luyện (T1 $\\rightarrow$ T4)")
    handles = l1 + l2 + l3 + [bars]
    labels = [h.get_label() for h in handles]
    ax1.legend(handles, labels, frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper left", fontsize=8.5)

    fig.savefig(OUT_DIR / "fig_5_4_longitudinal_retraining.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig_5_5_tau_and_poisoning(data: dict) -> None:
    """2-panel Engineering Validation: (a) tau trade-off curve, (b) Data poisoning defense."""
    tau_rows = data["exp4_hyperparameter_tau"]
    pois = data["exp5_data_poisoning"]["scenarios"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5), constrained_layout=True)

    # Panel (a): tau sweep (NDCG@10 vs Catalog Coverage@10)
    taus = [r["tau"] for r in tau_rows]
    ndcgs = [r["warm_ndcg10"] for r in tau_rows]
    covs = [r["warm_coverage10"] * 100.0 for r in tau_rows]
    x_pos = np.arange(len(taus))

    l1 = ax1.plot(x_pos, ndcgs, color=NAVY, marker="o", linewidth=2.2, markersize=7, label="Warm NDCG@10 (trục trái)")
    for xi, v in zip(x_pos, ndcgs):
        dx, dy = (-16, 8) if xi == 2 else (0, 8)
        ax1.annotate(
            vn_num(v, 4), xy=(xi, v), xytext=(dx, dy), textcoords="offset points",
            ha="center", fontsize=8.2, fontweight="bold", color=NAVY,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85),
        )
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"$\\tau={str(f'{t:g}').replace('.', '{,}')}$" for t in taus], fontsize=9.0)
    ax1.set_ylabel("NDCG@10 (nhóm $n_u \\geq 1$)", color=NAVY)
    ax1.set_ylim(min(ndcgs) * 0.86, max(ndcgs) * 1.12)
    ax1.grid(True)
    ax1.spines["top"].set_visible(False)

    ax1_r = ax1.twinx()
    l2 = ax1_r.plot(x_pos, covs, color=TEAL, marker="s", linestyle="--", linewidth=2.2, markersize=6.5, label="Catalog Coverage@10 (%, trục phải)")
    for xi, c in zip(x_pos, covs):
        dx, dy = (16, -15) if xi == 2 else (0, -15)
        ax1_r.annotate(
            f"{vn_num(c, 1)}%", xy=(xi, c), xytext=(dx, dy), textcoords="offset points",
            ha="center", fontsize=8.0, color=TEAL, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85),
        )
    ax1_r.set_ylabel("Catalog Coverage@10 (%)", color=TEAL)
    ax1_r.set_ylim(66, 105)
    ax1_r.spines["top"].set_visible(False)
    ax1.set_title("(a) Đánh đổi Chính xác vs. Độ bao phủ theo ngưỡng $\\tau$")
    handles = l1 + l2
    ax1.legend(handles, [h.get_label() for h in handles], frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="lower left", fontsize=8.2)

    # Panel (b): Data Poisoning Stress Test
    bots = [r["n_bots"] for r in pois]
    no_g = [r["no_guard_top10_pct"] for r in pois]
    wi_g = [r["with_guard_top10_pct"] for r in pois]
    xb = np.arange(len(bots))
    w = 0.36
    b1 = ax2.bar(xb - w / 2, no_g, width=w, color=RED_ACC, edgecolor="#0F172A", linewidth=0.6, label="Không có bộ lọc chống đầu độc")
    b2 = ax2.bar(xb + w / 2, wi_g, width=w, color=TEAL, edgecolor="#0F172A", linewidth=0.6, label="Có bộ lọc (watched_seconds $\\geq 120\\text{s}$)")
    for bar in b1:
        h = bar.get_height()
        ax2.annotate(f"{vn_num(h, 2)}%", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.2, color=RED_ACC, fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        ax2.annotate(f"{vn_num(h, 2)}%", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.2, color=TEAL, fontweight="bold")

    ax2.set_xticks(xb)
    ax2.set_xticklabels([f"{b} bot" for b in bots], fontsize=9.0)
    ax2.set_ylabel("Tỷ lệ khóa bị thao túng lọt Top-10 (%)")
    ax2.set_ylim(0, max(max(no_g), 1.0) * 1.35)
    ax2.set_title("(b) Kiểm thử chống đầu độc dữ liệu (Bandwagon Attack)")
    ax2.grid(axis="y")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper left", fontsize=8.3)

    fig.savefig(OUT_DIR / "fig_5_5_tau_and_poisoning.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    data = load_data()
    plot_fig_5_2_model_comparison(data)
    plot_fig_5_3_subgroup_analysis(data)
    plot_fig_5_4_longitudinal(data)
    plot_fig_5_5_tau_and_poisoning(data)
    print("Generated all 4 publication-quality charts in", OUT_DIR)


if __name__ == "__main__":
    main()

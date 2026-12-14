import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager


# ==========================================
# 1. 路径配置
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "results"

LM_DIR = RESULT_DIR / "language_model"
NB_DIR = RESULT_DIR / "classification"

COMPARISON_DIR = NB_DIR / "comparison"
ANALYSIS_DIR = NB_DIR / "analysis"

FIGURE_DIR = RESULT_DIR / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. 绘图配置
# ==========================================

available_fonts = {
    font.name
    for font in font_manager.fontManager.ttflist
}

font_candidates = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "SimSun"
]

for font in font_candidates:
    if font in available_fonts:
        plt.rcParams["font.sans-serif"] = [font]
        print("绘图字体：", font)
        break
else:
    print("警告：未检测到常用中文字体")

plt.rcParams.update({
    "axes.unicode_minus": False,
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False
})

COLORS = [
    "#4477AA",
    "#EE8866",
    "#228833",
    "#CCBB44",
    "#AA3377"
]

METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1"
]

METRIC_NAMES = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1"
]


# ==========================================
# 3. 公共函数
# ==========================================

def load_json(path):

    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_figure(fig, filename):

    path = FIGURE_DIR / filename

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print("已生成：", filename)


def grouped_bar(
    ax,
    labels,
    series,
    ylabel,
    title,
    percent=False,
    annotate=True
):

    x = np.arange(len(labels))

    width = 0.8 / len(series)

    for index, (name, values) in enumerate(
        series.items()
    ):

        offset = (
            index - (len(series) - 1) / 2
        ) * width

        bars = ax.bar(
            x + offset,
            values,
            width,
            label=name,
            color=COLORS[index % len(COLORS)]
        )

        if annotate:

            ax.bar_label(
                bars,
                fmt="%.1f" if percent else "%.0f",
                padding=3,
                fontsize=8
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ax.set_ylabel(ylabel)
    ax.set_title(title)

    if percent:
        ax.set_ylim(0, 112)

    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)

    ax.set_axisbelow(True)


# ==========================================
# 4. 加载全部实验结果
# ==========================================

stats = load_json(
    RESULT_DIR / "statistics.json"
)

preprocess = load_json(
    RESULT_DIR / "processed"
    / "preprocess_statistics.json"
)

lm_results = load_json(
    LM_DIR / "lm_results.json"
)

lm_search = load_json(
    LM_DIR / "tuning" / "smoothing_search.json"
)

lm_tuned = load_json(
    LM_DIR / "tuning" / "tuned_results.json"
)

bigram_coverage = load_json(
    LM_DIR / "tuning" / "bigram_coverage.json"
)

nb_results = load_json(
    NB_DIR / "nb_results.json"
)

alpha_search = load_json(
    COMPARISON_DIR / "alpha_search.json"
)

nb_tuned = load_json(
    COMPARISON_DIR / "tuned_nb_results.json"
)

overlap = load_json(
    COMPARISON_DIR / "overlap_evaluation.json"
)

analysis = load_json(
    ANALYSIS_DIR / "error_analysis_summary.json"
)

changes = load_json(
    ANALYSIS_DIR / "prediction_changes.json"
)

sentiment = load_json(
    ANALYSIS_DIR / "sentiment_words.json"
)


# ==========================================
# Figure 01：数据集类别分布
# ==========================================

def figure_01():

    names = ["train", "dev", "test"]

    fig, ax = plt.subplots(figsize=(8, 5))

    grouped_bar(
        ax,
        ["Train", "Dev", "Test"],
        {
            "正向": [
                stats[name]["positive"]
                for name in names
            ],
            "负向": [
                stats[name]["negative"]
                for name in names
            ]
        },
        "样本数量",
        "数据集类别分布"
    )

    save_figure(
        fig,
        "01_dataset_distribution.png"
    )


# ==========================================
# Figure 02：数据清洗
# ==========================================

def figure_02():

    names = [
        "train_original",
        "train_deduplicated",
        "train_clean"
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    grouped_bar(
        ax,
        ["Original", "Deduplicated", "Clean"],
        {
            "正向": [
                preprocess[name]["positive"]
                for name in names
            ],
            "负向": [
                preprocess[name]["negative"]
                for name in names
            ]
        },
        "训练样本数量",
        "数据清洗前后的类别分布"
    )

    save_figure(
        fig,
        "02_data_cleaning.png"
    )


# ==========================================
# Figure 03：语言模型性能
# ==========================================

def figure_03():

    labels = list(lm_results.keys())

    values = [
        lm_results[name]["evaluation"]["perplexity"]
        for name in labels
    ]

    colors = [
        COLORS[1]
        if name == "LM-02"
        else COLORS[0]
        for name in labels
    ]

    fig, ax = plt.subplots(figsize=(11, 5))

    bars = ax.bar(
        labels,
        values,
        color=colors
    )

    ax.bar_label(
        bars,
        fmt="%.1f",
        padding=4,
        fontsize=9
    )

    ax.set_ylim(0, max(values) * 1.18)

    ax.set_ylabel("Perplexity")
    ax.set_title("八组语言模型困惑度对比")

    ax.text(
        0.01,
        0.98,
        "橙色：作业必做实验；不同词表组不宜直接排名",
        transform=ax.transAxes,
        va="top",
        fontsize=9
    )

    ax.grid(axis="y", alpha=0.2)

    save_figure(
        fig,
        "03_language_model_perplexity.png"
    )


# ==========================================
# Figure 04：语言模型参数搜索
# ==========================================

def figure_04():

    fig, ax = plt.subplots(figsize=(9, 5))

    for index, model in enumerate(
        ["Unigram", "Bigram"]
    ):

        rows = sorted(
            [
                row for row in lm_search
                if row["model"] == model
            ],
            key=lambda row: row["k"]
        )

        x = [row["k"] for row in rows]

        y = [
            row["dev_perplexity"]
            for row in rows
        ]

        ax.plot(
            x,
            y,
            marker="o",
            color=COLORS[index],
            label=model
        )

        best = min(
            rows,
            key=lambda row: row["dev_perplexity"]
        )

        ax.scatter(
            best["k"],
            best["dev_perplexity"],
            color=COLORS[index],
            s=100,
            zorder=4
        )

        ax.annotate(
            f'k={best["k"]:g}',
            (
                best["k"],
                best["dev_perplexity"]
            ),
            xytext=(8, 12),
            textcoords="offset points"
        )

    ax.set_xscale("log")
    ax.set_xlabel("平滑参数 k")
    ax.set_ylabel("Dev Perplexity")
    ax.set_title("语言模型平滑参数敏感性")

    ax.legend(frameon=False)
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        "04_lm_smoothing.png"
    )


# ==========================================
# Figure 05：语言模型优化前后
# ==========================================

def figure_05():

    models = ["Unigram", "Bigram"]

    fig, ax = plt.subplots(figsize=(8, 5))

    grouped_bar(
        ax,
        models,
        {
            "优化前": [
                lm_tuned[name]["baseline_test"]
                ["perplexity"]
                for name in models
            ],
            "优化后": [
                lm_tuned[name]["tuned_test"]
                ["perplexity"]
                for name in models
            ]
        },
        "Test Perplexity",
        "语言模型参数优化前后对比"
    )

    save_figure(
        fig,
        "05_lm_optimization.png"
    )


# ==========================================
# Figure 06：分类性能
# ==========================================

def figure_06():

    labels = list(nb_results.keys())

    series = {}

    for key, name in zip(
        METRICS,
        METRIC_NAMES
    ):

        series[name] = [
            nb_results[label]["metrics"][key] * 100
            for label in labels
        ]

    fig, ax = plt.subplots(figsize=(12, 6))

    grouped_bar(
        ax,
        labels,
        series,
        "分类指标（%）",
        "五组朴素贝叶斯分类性能对比",
        percent=True
    )

    save_figure(
        fig,
        "06_nb_performance.png"
    )


# ==========================================
# Figure 07：混淆矩阵
# ==========================================

def figure_07():

    matrix = np.array(
        nb_results["NB-01"]["metrics"]
        ["confusion_matrix"]
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    image = ax.imshow(
        matrix,
        cmap="Blues"
    )

    threshold = matrix.max() / 2

    for i in range(2):

        for j in range(2):

            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                fontsize=20,
                color=(
                    "white"
                    if matrix[i, j] > threshold
                    else "black"
                )
            )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["负向", "正向"])
    ax.set_yticklabels(["负向", "正向"])

    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")

    ax.set_title("Original-Word 混淆矩阵")

    fig.colorbar(image, ax=ax)

    save_figure(
        fig,
        "07_confusion_matrix.png"
    )


# ==========================================
# Figure 08：分类参数搜索
# ==========================================

def figure_08():

    fig, ax = plt.subplots(figsize=(9, 5))

    names = [
        "Original-Word",
        "Clean-Word"
    ]

    for index, name in enumerate(names):

        rows = sorted(
            [
                row for row in alpha_search
                if row["experiment"] == name
            ],
            key=lambda row: row["alpha"]
        )

        ax.plot(
            [row["alpha"] for row in rows],
            [row["dev_f1"] * 100 for row in rows],
            marker="o",
            label=name,
            color=COLORS[index]
        )

        best = max(
            rows,
            key=lambda row: (
                row["dev_f1"],
                row["dev_accuracy"],
                -row["alpha"]
            )
        )

        ax.scatter(
            best["alpha"],
            best["dev_f1"] * 100,
            s=100,
            color=COLORS[index]
        )

    ax.set_xscale("log")
    ax.set_xlabel("平滑参数 α")
    ax.set_ylabel("Dev F1（%）")

    ax.set_title("朴素贝叶斯平滑参数敏感性")

    ax.legend(frameon=False)
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        "08_nb_alpha_search.png"
    )


# ==========================================
# Figure 09：分类参数优化
# ==========================================

def figure_09():

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5)
    )

    for ax, result in zip(
        axes,
        nb_tuned
    ):

        grouped_bar(
            ax,
            METRIC_NAMES,
            {
                "优化前": [
                    result["baseline_test"][key] * 100
                    for key in METRICS
                ],
                "优化后": [
                    result["tuned_test"][key] * 100
                    for key in METRICS
                ]
            },
            "分类指标（%）",
            result["experiment"],
            percent=True
        )

    save_figure(
        fig,
        "09_nb_optimization.png"
    )


# ==========================================
# Figure 10：重复数据影响
# ==========================================

def figure_10():

    names = [
        "Original-Word",
        "Deduplicated-Word",
        "Clean-Word"
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    series = {}

    for subset in ["Seen", "Unseen"]:

        series[subset] = [

            next(
                row["accuracy"] * 100
                for row in overlap
                if row["experiment"] == name
                and row["subset"] == subset
            )

            for name in names

        ]

    grouped_bar(
        ax,
        ["Original", "Deduplicated", "Clean"],
        series,
        "Accuracy（%）",
        "重复与非重复测试子集性能对比",
        percent=True
    )

    save_figure(
        fig,
        "10_overlap_impact.png"
    )


# ==========================================
# 通用分组准确率折线图
# ==========================================

def plot_group_accuracy(
    group_type,
    title,
    xlabel,
    filename
):

    fig, ax = plt.subplots(figsize=(10, 5))

    for index, (name, summary) in enumerate(
        analysis.items()
    ):

        rows = summary[group_type]

        labels = [
            row["group"]
            for row in rows
        ]

        values = [

            row["accuracy"] * 100

            if row["accuracy"] is not None
            else np.nan

            for row in rows

        ]

        ax.plot(
            labels,
            values,
            marker="o",
            linewidth=2,
            label=name,
            color=COLORS[index]
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Accuracy（%）")

    ax.set_ylim(0, 105)

    ax.set_title(title)
    ax.legend(frameon=False)

    ax.grid(alpha=0.2)

    save_figure(fig, filename)


# ==========================================
# Figure 11：评论长度
# ==========================================

def figure_11():

    plot_group_accuracy(
        "length_groups",
        "评论长度与分类性能",
        "评论词数",
        "11_length_analysis.png"
    )


# ==========================================
# Figure 12：判别词
# ==========================================

def figure_12():

    words = sentiment["Original-Tuned"]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 6)
    )

    configurations = [

        (
            "positive_words",
            "正向判别词",
            COLORS[0]
        ),

        (
            "negative_words",
            "负向判别词",
            COLORS[1]
        )

    ]

    for ax, (key, title, color) in zip(
        axes,
        configurations
    ):

        rows = words[key][:10]

        rows = list(reversed(rows))

        ax.barh(
            [row["word"] for row in rows],
            [
                row["sentiment_score"]
                for row in rows
            ],
            color=color
        )

        ax.set_title(title)
        ax.set_xlabel("对数条件概率差")

        ax.axvline(
            0,
            color="black",
            linewidth=0.7
        )

    save_figure(
        fig,
        "12_discriminative_words.png"
    )


# ==========================================
# Figure 13：OOV比例
# ==========================================

def figure_13():

    plot_group_accuracy(
        "oov_groups",
        "OOV比例与分类性能",
        "未登录词比例",
        "13_oov_analysis.png"
    )


# ==========================================
# Figure 14：置信度分析
# ==========================================

def figure_14():

    plot_group_accuracy(
        "confidence_groups",
        "预测置信度区间与实际准确率",
        "模型后验概率区间",
        "14_confidence_analysis.png"
    )


# ==========================================
# Figure 15：参数优化预测变化
# ==========================================

def figure_15():

    models = ["Original", "Clean"]

    fig, ax = plt.subplots(figsize=(8, 5))

    grouped_bar(
        ax,
        models,
        {
            "修正错误": [
                changes[name]["corrected_errors"]
                for name in models
            ],
            "新增错误": [
                changes[name]["new_errors"]
                for name in models
            ]
        },
        "样本数量",
        "参数优化后的预测变化"
    )

    save_figure(
        fig,
        "15_prediction_changes.png"
    )


# ==========================================
# Figure 16：Bigram覆盖率
# ==========================================

def figure_16():

    splits = ["dev", "test"]

    fig, ax = plt.subplots(figsize=(8, 5))

    grouped_bar(
        ax,
        ["Dev", "Test"],
        {
            "已见Bigram": [
                bigram_coverage[name]
                ["seen_bigram_rate"] * 100
                for name in splits
            ],
            "未见Bigram": [
                bigram_coverage[name]
                ["unseen_bigram_rate"] * 100
                for name in splits
            ],
            "未见上下文": [
                bigram_coverage[name]
                ["unseen_context_rate"] * 100
                for name in splits
            ]
        },
        "比例（%）",
        "Bigram词对与上下文覆盖情况",
        percent=True
    )

    save_figure(
        fig,
        "16_bigram_coverage.png"
    )


# ==========================================
# 主程序
# ==========================================

def main():

    print("=" * 60)
    print("自然语言处理作业二：实验可视化")
    print("=" * 60)

    functions = [
        figure_01,
        figure_02,
        figure_03,
        figure_04,
        figure_05,
        figure_06,
        figure_07,
        figure_08,
        figure_09,
        figure_10,
        figure_11,
        figure_12,
        figure_13,
        figure_14,
        figure_15,
        figure_16
    ]

    for function in functions:

        function()

    generated = [

        path

        for path in FIGURE_DIR.glob("*.png")

        if path.name[:2].isdigit()

    ]

    print("\n===== 图表生成结果 =====")

    for path in sorted(generated):

        size = path.stat().st_size / 1024

        print(
            f"{path.name:<45} "
            f"{size:.2f} KB"
        )

    print("\n图表目录：")
    print(FIGURE_DIR)

    print("本轮绘图任务数：", len(functions))

    assert len(functions) == 16

    print("\n" + "=" * 60)
    print("全部实验图表绘制完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
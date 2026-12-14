import csv
import json
import math
import time

from pathlib import Path

from language_model import (
    UnigramModel,
    BigramModel,
    build_vocabulary,
    evaluate_perplexity
)


# ==========================================
# 1. 路径及参数配置
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "results"
PROCESSED_DIR = RESULT_DIR / "processed"

OUTPUT_DIR = (
    RESULT_DIR / "language_model" / "tuning"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

K_VALUES = [
    0.0001,
    0.0005,
    0.001,
    0.005,
    0.01,
    0.05,
    0.1,
    0.2,
    0.5,
    1.0,
    2.0
]

BASELINE_K = 0.1


# ==========================================
# 2. 数据读取与保存
# ==========================================

def load_documents(filename):

    path = PROCESSED_DIR / filename

    with open(
        path,
        encoding="utf-8"
    ) as f:

        samples = json.load(f)

    return [
        sample["tokens"]
        for sample in samples
    ]


def save_json(data, filename):

    with open(
        OUTPUT_DIR / filename,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2
        )


# ==========================================
# 3. 平滑参数配置
# ==========================================

def set_smoothing(model, k):

    if not math.isfinite(k) or k <= 0:

        raise ValueError(
            "平滑参数必须是有限正数"
        )

    model.k = float(k)


# ==========================================
# 4. 开发集参数搜索
# ==========================================

def tune_model(
    model_name,
    model,
    dev_documents
):

    print(
        f"\n===== {model_name} 参数搜索 ====="
    )

    results = []

    for k in K_VALUES:

        set_smoothing(model, k)

        start = time.perf_counter()

        evaluation = evaluate_perplexity(
            model,
            dev_documents
        )

        elapsed = (
            time.perf_counter() - start
        )

        assert math.isfinite(
            evaluation["perplexity"]
        )

        assert evaluation["perplexity"] >= 1

        result = {

            "model": model_name,

            "k": k,

            "dev_perplexity": (
                evaluation["perplexity"]
            ),

            "dev_cross_entropy_bits": (
                evaluation["cross_entropy_bits"]
            ),

            "dev_unknown_rate": (
                evaluation["unknown_rate"]
            ),

            "dev_predicted_tokens": (
                evaluation["predicted_tokens"]
            ),

            "evaluation_seconds": elapsed

        }

        results.append(result)

        print(

            f"k={k:<9g} | "

            f'Dev PPL='
            f'{result["dev_perplexity"]:12.6f}'

        )

    # 仅使用开发集选择最佳参数

    best = min(

        results,

        key=lambda item: (
            item["dev_perplexity"],
            item["k"]
        )

    )

    print("\n最佳平滑参数：", best["k"])

    print(

        "最低开发集困惑度："

        f'{best["dev_perplexity"]:.6f}'

    )

    if best["k"] in (
        min(K_VALUES),
        max(K_VALUES)
    ):

        print(
            "提示：最佳参数位于搜索边界，"
            "后续可考虑扩展搜索范围。"
        )

    return results, best


# ==========================================
# 5. 测试集最终评价
# ==========================================

def evaluate_final(
    model_name,
    model,
    best,
    test_documents
):

    print(
        f"\n===== {model_name} 最终评价 ====="
    )

    # 原始平滑参数

    set_smoothing(
        model,
        BASELINE_K
    )

    baseline = evaluate_perplexity(

        model,

        test_documents

    )

    # 开发集选择的最佳参数

    set_smoothing(
        model,
        best["k"]
    )

    tuned = evaluate_perplexity(

        model,

        test_documents

    )

    baseline_ppl = baseline["perplexity"]

    tuned_ppl = tuned["perplexity"]

    improvement = (

        (baseline_ppl - tuned_ppl)

        / baseline_ppl

        * 100

    )

    result = {

        "model": model_name,

        "baseline_k": BASELINE_K,

        "best_k": best["k"],

        "best_dev_perplexity": (
            best["dev_perplexity"]
        ),

        "baseline_test": baseline,

        "tuned_test": tuned,

        "ppl_reduction_percent": (
            improvement
        )

    }

    print("原始参数：", BASELINE_K)

    print("最佳参数：", best["k"])

    print(
        f"原始测试集PPL：{baseline_ppl:.6f}"
    )

    print(
        f"优化测试集PPL：{tuned_ppl:.6f}"
    )

    print(
        f"PPL下降比例：{improvement:.4f}%"
    )

    return result


# ==========================================
# 6. 二元词对覆盖情况
# ==========================================

def analyze_bigram_coverage(
    model,
    documents
):

    from language_model import BOS, EOS

    total = 0
    seen = 0
    unseen = 0

    seen_context = 0
    unseen_context = 0

    for tokens in documents:

        sequence = (

            [BOS]

            + model.encode(tokens)

            + [EOS]

        )

        for previous, current in zip(
            sequence,
            sequence[1:]
        ):

            total += 1

            if model.bigram_counts[
                (previous, current)
            ] > 0:

                seen += 1

            else:

                unseen += 1

            if model.context_counts[
                previous
            ] > 0:

                seen_context += 1

            else:

                unseen_context += 1

    assert total == seen + unseen

    assert total == (
        seen_context + unseen_context
    )

    result = {

        "total_bigrams": total,

        "seen_bigrams": seen,

        "unseen_bigrams": unseen,

        "seen_bigram_rate": seen / total,

        "unseen_bigram_rate": unseen / total,

        "seen_contexts": seen_context,

        "unseen_contexts": unseen_context,

        "unseen_context_rate": (
            unseen_context / total
        )

    }

    return result


# ==========================================
# 7. 保存参数搜索 CSV
# ==========================================

def save_search_csv(results):

    columns = [

        "model",

        "k",

        "dev_perplexity",

        "dev_cross_entropy_bits",

        "dev_unknown_rate",

        "dev_predicted_tokens",

        "evaluation_seconds"

    ]

    with open(

        OUTPUT_DIR / "smoothing_search.csv",

        "w",

        encoding="utf-8-sig",

        newline=""

    ) as f:

        writer = csv.DictWriter(

            f,

            fieldnames=columns

        )

        writer.writeheader()

        writer.writerows(results)


# ==========================================
# 8. 保存最终评价 CSV
# ==========================================

def save_final_csv(results):

    columns = [

        "model",

        "baseline_k",

        "best_k",

        "best_dev_perplexity",

        "baseline_test_perplexity",

        "tuned_test_perplexity",

        "ppl_reduction_percent"

    ]

    with open(

        OUTPUT_DIR / "tuned_results.csv",

        "w",

        encoding="utf-8-sig",

        newline=""

    ) as f:

        writer = csv.DictWriter(

            f,

            fieldnames=columns

        )

        writer.writeheader()

        for name, result in results.items():

            writer.writerow({

                "model": name,

                "baseline_k": (
                    result["baseline_k"]
                ),

                "best_k": result["best_k"],

                "best_dev_perplexity": (
                    result["best_dev_perplexity"]
                ),

                "baseline_test_perplexity": (
                    result["baseline_test"]
                    ["perplexity"]
                ),

                "tuned_test_perplexity": (
                    result["tuned_test"]
                    ["perplexity"]
                ),

                "ppl_reduction_percent": (
                    result["ppl_reduction_percent"]
                )

            })


# ==========================================
# 9. 主程序
# ==========================================

def main():

    print("=" * 60)

    print("自然语言处理作业二：平滑参数实验")

    print("=" * 60)

    # --------------------------------------
    # 读取数据
    # --------------------------------------

    train = load_documents(
        "train_original.json"
    )

    dev = load_documents(
        "dev.json"
    )

    test = load_documents(
        "test.json"
    )

    assert len(train) == 9600
    assert len(dev) == 1200
    assert len(test) == 1200

    vocabulary = build_vocabulary(train)

    assert len(vocabulary) == 35091

    print("\n===== 实验配置 =====")

    print("Train：", len(train))

    print("Dev：", len(dev))

    print("Test：", len(test))

    print("词表大小：", len(vocabulary))

    print("候选参数：", K_VALUES)

    # --------------------------------------
    # 训练两个语言模型
    # --------------------------------------

    print("\n训练 Unigram 模型...")

    unigram = UnigramModel(

        vocabulary,

        k=BASELINE_K

    ).fit(train)

    print("训练 Bigram 模型...")

    bigram = BigramModel(

        vocabulary,

        k=BASELINE_K

    ).fit(train)

    models = {

        "Unigram": unigram,

        "Bigram": bigram

    }

    # --------------------------------------
    # 开发集参数搜索
    # --------------------------------------

    search_results = []

    best_parameters = {}

    for name, model in models.items():

        results, best = tune_model(

            name,

            model,

            dev

        )

        search_results.extend(results)

        best_parameters[name] = best

    # --------------------------------------
    # 固定最佳参数后评价测试集
    # --------------------------------------

    final_results = {}

    for name, model in models.items():

        result = evaluate_final(

            name,

            model,

            best_parameters[name],

            test

        )

        final_results[name] = result

    # --------------------------------------
    # Bigram 覆盖率分析
    # --------------------------------------

    coverage = {

        "dev": analyze_bigram_coverage(
            bigram,
            dev
        ),

        "test": analyze_bigram_coverage(
            bigram,
            test
        )

    }

    print("\n===== Bigram覆盖率分析 =====")

    for split, result in coverage.items():

        print(f"\n{split}：")

        print(

            "二元词对总次数：",

            result["total_bigrams"]

        )

        print(

            "已见二元词对次数：",

            result["seen_bigrams"]

        )

        print(

            "未见二元词对次数：",

            result["unseen_bigrams"]

        )

        print(

            f'未见二元词对比例：'
            f'{result["unseen_bigram_rate"]:.4%}'

        )

        print(

            f'未见上下文比例：'
            f'{result["unseen_context_rate"]:.4%}'

        )

    # --------------------------------------
    # 一致性验证
    # --------------------------------------

    assert len(search_results) == 22

    assert coverage["test"][
        "total_bigrams"
    ] == 81217

    for result in search_results:

        assert result[
            "dev_predicted_tokens"
        ] == 81918

    # 检查基准结果是否与上一轮一致

    expected_baseline = {

        "Unigram": 1201.821018,

        "Bigram": 1481.348571

    }

    for name, expected in (
        expected_baseline.items()
    ):

        actual = final_results[name][
            "baseline_test"
        ]["perplexity"]

        assert math.isclose(

            actual,

            expected,

            rel_tol=1e-8,

            abs_tol=1e-6

        ), f"{name} 基准结果不一致"

    print("\n全部一致性检查通过！")

    # --------------------------------------
    # 综合结果
    # --------------------------------------

    print("\n===== 最终性能对比 =====")

    print(

        f'{"Model":<12}'

        f'{"Best k":>12}'

        f'{"Base PPL":>15}'

        f'{"Tuned PPL":>15}'

        f'{"Reduction":>15}'

    )

    for name, result in final_results.items():

        base = result[
            "baseline_test"
        ]["perplexity"]

        tuned = result[
            "tuned_test"
        ]["perplexity"]

        reduction = result[
            "ppl_reduction_percent"
        ]

        print(

            f'{name:<12}'

            f'{result["best_k"]:>12g}'

            f'{base:>15.4f}'

            f'{tuned:>15.4f}'

            f'{reduction:>14.4f}%'

        )

    # --------------------------------------
    # 保存结果
    # --------------------------------------

    save_json(

        search_results,

        "smoothing_search.json"

    )

    save_json(

        best_parameters,

        "best_parameters.json"

    )

    save_json(

        final_results,

        "tuned_results.json"

    )

    save_json(

        coverage,

        "bigram_coverage.json"

    )

    save_search_csv(search_results)

    save_final_csv(final_results)

    print("\n结果保存路径：")

    print(OUTPUT_DIR)

    print("\n" + "=" * 60)

    print("平滑参数实验完成！")

    print("=" * 60)


if __name__ == "__main__":

    main()
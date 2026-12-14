import csv
import json
import math

import numpy as np

from pathlib import Path

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

from naive_bayes import MultinomialNaiveBayes
from classification_metrics import evaluate_classification


# ==========================================
# 1. 路径及实验参数
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

RESULT_DIR = BASE_DIR / "results"

PROCESSED_DIR = RESULT_DIR / "processed"

CLASSIFICATION_DIR = RESULT_DIR / "classification"

OUTPUT_DIR = CLASSIFICATION_DIR / "comparison"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALPHA_VALUES = [
    0.001,
    0.005,
    0.01,
    0.05,
    0.1,
    0.2,
    0.5,
    1.0,
    2.0,
    5.0,
    10.0
]

BASELINE_ALPHA = 1.0


# ==========================================
# 2. 数据读取与保存
# ==========================================

def load_dataset(filename):

    with open(
        PROCESSED_DIR / filename,
        encoding="utf-8"
    ) as f:

        return json.load(f)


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


def save_csv(rows, filename):

    if not rows:
        return

    columns = list(rows[0].keys())

    with open(
        OUTPUT_DIR / filename,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=columns
        )

        writer.writeheader()
        writer.writerows(rows)


def extract_data(samples, feature="tokens"):

    documents = [
        sample[feature]
        for sample in samples
    ]

    labels = [
        sample["label"]
        for sample in samples
    ]

    return documents, labels


# ==========================================
# 3. 打印分类指标
# ==========================================

def print_metrics(metrics):

    print(f'Accuracy: {metrics["accuracy"]:.4%}')

    print(f'Precision: {metrics["precision"]:.4%}')

    print(f'Recall: {metrics["recall"]:.4%}')

    print(f'F1: {metrics["f1"]:.4%}')


# ==========================================
# 4. sklearn 对照验证
# ==========================================

def identity_analyzer(tokens):

    # 直接使用已经完成的分词结果，
    # 避免 sklearn 再次进行分词。
    return tokens


def compare_with_sklearn(
    name,
    train_samples,
    test_samples,
    feature="tokens"
):

    print(f"\n===== sklearn验证：{name} =====")

    train_documents, train_labels = extract_data(
        train_samples,
        feature
    )

    test_documents, test_labels = extract_data(
        test_samples,
        feature
    )

    # --------------------------------------
    # 自主实现模型
    # --------------------------------------

    custom_model = MultinomialNaiveBayes(
        alpha=BASELINE_ALPHA
    ).fit(
        train_documents,
        train_labels
    )

    custom_predictions = custom_model.predict(
        test_documents
    )

    # --------------------------------------
    # sklearn 词频特征矩阵
    # --------------------------------------

    vectorizer = CountVectorizer(
        analyzer=identity_analyzer,
        lowercase=False
    )

    x_train = vectorizer.fit_transform(
        train_documents
    )

    x_test = vectorizer.transform(
        test_documents
    )

    feature_names = vectorizer.get_feature_names_out()

    assert set(feature_names) == custom_model.vocabulary

    # --------------------------------------
    # sklearn 模型
    # --------------------------------------

    sklearn_model = MultinomialNB(
        alpha=BASELINE_ALPHA,
        fit_prior=True
    )

    sklearn_model.fit(
        x_train,
        train_labels
    )

    sklearn_predictions = (
        sklearn_model.predict(x_test)
        .tolist()
    )

    # --------------------------------------
    # 预测结果比较
    # --------------------------------------

    matched = sum(

        a == b

        for a, b in zip(
            custom_predictions,
            sklearn_predictions
        )

    )

    agreement = matched / len(test_labels)

    # --------------------------------------
    # 类别先验误差
    # --------------------------------------

    prior_errors = []

    for index, label in enumerate(
        sklearn_model.classes_
    ):

        error = abs(

            custom_model.class_log_prior[int(label)]

            - sklearn_model.class_log_prior_[index]

        )

        prior_errors.append(float(error))

    max_prior_error = max(prior_errors)

    # --------------------------------------
    # 特征条件概率误差
    # --------------------------------------

    max_feature_error = 0.0

    for class_index, label in enumerate(
        sklearn_model.classes_
    ):

        label = int(label)

        for feature_index, word in enumerate(
            feature_names
        ):

            custom_log_probability = (
                custom_model.feature_log_prob[label].get(

                    word,

                    custom_model.default_log_prob[label]

                )
            )

            sklearn_log_probability = (
                sklearn_model.feature_log_prob_[
                    class_index,
                    feature_index
                ]
            )

            error = abs(

                custom_log_probability

                - sklearn_log_probability

            )

            max_feature_error = max(
                max_feature_error,
                float(error)
            )

    # --------------------------------------
    # 联合对数分数比较
    # --------------------------------------

    custom_scores = np.array([

        [
            custom_model.joint_log_scores(tokens)[label]
            for label in [0, 1]
        ]

        for tokens in test_documents

    ])

    sklearn_scores = (

        x_test @ sklearn_model.feature_log_prob_.T

        + sklearn_model.class_log_prior_

    )

    max_score_error = float(

        np.max(
            np.abs(custom_scores - sklearn_scores)
        )

    )

    # --------------------------------------
    # 性能评价
    # --------------------------------------

    custom_metrics = evaluate_classification(
        test_labels,
        custom_predictions
    )

    sklearn_metrics = evaluate_classification(
        test_labels,
        sklearn_predictions
    )

    result = {

        "name": name,

        "train_samples": len(train_samples),

        "test_samples": len(test_samples),

        "vocabulary_size": len(feature_names),

        "matched_predictions": matched,

        "different_predictions": (
            len(test_samples) - matched
        ),

        "prediction_agreement": agreement,

        "max_log_prior_error": max_prior_error,

        "max_feature_log_probability_error": (
            max_feature_error
        ),

        "max_joint_log_score_error": (
            max_score_error
        ),

        "custom_metrics": custom_metrics,

        "sklearn_metrics": sklearn_metrics

    }

    print("词表大小：", len(feature_names))

    print("一致预测数：", matched)

    print(
        "不同预测数：",
        result["different_predictions"]
    )

    print(f"预测一致率：{agreement:.4%}")

    print(
        f"最大先验对数概率误差："
        f"{max_prior_error:.12e}"
    )

    print(
        f"最大特征对数概率误差："
        f"{max_feature_error:.12e}"
    )

    print(
        f"最大联合对数分数误差："
        f"{max_score_error:.12e}"
    )

    print("\n自主实现结果：")
    print_metrics(custom_metrics)

    print("\nsklearn结果：")
    print_metrics(sklearn_metrics)

    # 浮点数容差检查

    assert max_prior_error < 1e-10

    assert max_feature_error < 1e-10

    assert max_score_error < 1e-7

    # 若出现不同预测，则额外检查
    # 是否属于几乎相等的分类分数

    for index, (a, b) in enumerate(
        zip(custom_predictions, sklearn_predictions)
    ):

        if a != b:

            score_gap = abs(
                custom_scores[index, 0]
                - custom_scores[index, 1]
            )

            assert score_gap < 1e-7, (
                "存在非浮点误差导致的预测不一致"
            )

    return result


# ==========================================
# 5. 平滑参数搜索
# ==========================================

def tune_alpha(
    name,
    train_samples,
    dev_samples,
    test_samples
):

    print(f"\n===== 平滑参数搜索：{name} =====")

    train_documents, train_labels = extract_data(
        train_samples
    )

    dev_documents, dev_labels = extract_data(
        dev_samples
    )

    test_documents, test_labels = extract_data(
        test_samples
    )

    search_results = []

    for alpha in ALPHA_VALUES:

        model = MultinomialNaiveBayes(
            alpha=alpha
        ).fit(
            train_documents,
            train_labels
        )

        predictions = model.predict(
            dev_documents
        )

        metrics = evaluate_classification(
            dev_labels,
            predictions
        )

        row = {

            "experiment": name,

            "alpha": alpha,

            "dev_accuracy": metrics["accuracy"],

            "dev_precision": metrics["precision"],

            "dev_recall": metrics["recall"],

            "dev_f1": metrics["f1"]

        }

        search_results.append(row)

        print(

            f"alpha={alpha:<8g} | "

            f'Accuracy={metrics["accuracy"]:.4%} | '

            f'F1={metrics["f1"]:.4%}'

        )

    # 优先选择开发集F1最高的参数。
    # F1相同时，选择Accuracy较高的参数。
    # 仍相同时，选择更小的alpha。

    best = max(

        search_results,

        key=lambda row: (

            row["dev_f1"],

            row["dev_accuracy"],

            -row["alpha"]

        )

    )

    best_alpha = best["alpha"]

    # --------------------------------------
    # 原始参数测试结果
    # --------------------------------------

    baseline_model = MultinomialNaiveBayes(
        alpha=BASELINE_ALPHA
    ).fit(
        train_documents,
        train_labels
    )

    baseline_predictions = baseline_model.predict(
        test_documents
    )

    baseline_metrics = evaluate_classification(
        test_labels,
        baseline_predictions
    )

    # --------------------------------------
    # 最佳参数测试结果
    # --------------------------------------

    tuned_model = MultinomialNaiveBayes(
        alpha=best_alpha
    ).fit(
        train_documents,
        train_labels
    )

    tuned_predictions = tuned_model.predict(
        test_documents
    )

    tuned_metrics = evaluate_classification(
        test_labels,
        tuned_predictions
    )

    result = {

        "experiment": name,

        "baseline_alpha": BASELINE_ALPHA,

        "best_alpha": best_alpha,

        "best_dev_metrics": best,

        "baseline_test": baseline_metrics,

        "tuned_test": tuned_metrics,

        "accuracy_change_pp": (

            tuned_metrics["accuracy"]

            - baseline_metrics["accuracy"]

        ) * 100,

        "f1_change_pp": (

            tuned_metrics["f1"]

            - baseline_metrics["f1"]

        ) * 100

    }

    print("\n最佳alpha：", best_alpha)

    print(
        f'最佳开发集F1：{best["dev_f1"]:.4%}'
    )

    print("\n优化前测试结果：")

    print_metrics(baseline_metrics)

    print("\n优化后测试结果：")

    print_metrics(tuned_metrics)

    print(

        f'F1变化：'
        f'{result["f1_change_pp"]:+.4f}个百分点'

    )

    return search_results, result


# ==========================================
# 6. 重复测试子集划分
# ==========================================

def split_test_by_overlap(
    original_train,
    test_samples
):

    train_texts = {

        sample["text"]

        for sample in original_train

    }

    seen = []
    unseen = []

    for sample in test_samples:

        if sample["text"] in train_texts:

            seen.append(sample)

        else:

            unseen.append(sample)

    assert len(seen) + len(unseen) == len(test_samples)

    assert seen and unseen

    statistics = {

        "total_test_samples": len(test_samples),

        "seen_samples": len(seen),

        "unseen_samples": len(unseen),

        "seen_unique_texts": len({

            sample["text"]

            for sample in seen

        }),

        "seen_positive": sum(
            sample["label"] == 1
            for sample in seen
        ),

        "seen_negative": sum(
            sample["label"] == 0
            for sample in seen
        ),

        "unseen_positive": sum(
            sample["label"] == 1
            for sample in unseen
        ),

        "unseen_negative": sum(
            sample["label"] == 0
            for sample in unseen
        ),

        "seen_rate": len(seen) / len(test_samples)

    }

    print("\n===== 测试集重复情况 =====")

    for key, value in statistics.items():

        print(f"{key}: {value}")

    return seen, unseen, statistics


# ==========================================
# 7. 重复数据影响分析
# ==========================================

def evaluate_overlap(
    name,
    train_samples,
    seen_test,
    unseen_test
):

    print(f"\n===== 重复数据分析：{name} =====")

    train_documents, train_labels = extract_data(
        train_samples
    )

    model = MultinomialNaiveBayes(
        alpha=BASELINE_ALPHA
    ).fit(
        train_documents,
        train_labels
    )

    results = []

    for subset_name, subset in [

        ("Seen", seen_test),

        ("Unseen", unseen_test)

    ]:

        documents, labels = extract_data(subset)

        predictions = model.predict(documents)

        metrics = evaluate_classification(
            labels,
            predictions
        )

        result = {

            "experiment": name,

            "subset": subset_name,

            "train_samples": len(train_samples),

            "test_samples": len(subset),

            **metrics

        }

        results.append(result)

        print(f"\n{subset_name}：")

        print("测试样本：", len(subset))

        print_metrics(metrics)

    return results


# ==========================================
# 8. 主程序
# ==========================================

def main():

    print("=" * 60)

    print("自然语言处理作业二：分类对照实验")

    print("=" * 60)

    # --------------------------------------
    # 加载数据
    # --------------------------------------

    original = load_dataset(
        "train_original.json"
    )

    deduplicated = load_dataset(
        "train_deduplicated.json"
    )

    clean = load_dataset(
        "train_clean.json"
    )

    dev = load_dataset("dev.json")

    test = load_dataset("test.json")

    assert len(original) == 9600
    assert len(deduplicated) == 8225
    assert len(clean) == 7566
    assert len(dev) == 1200
    assert len(test) == 1200

    # --------------------------------------
    # 实验06-A：sklearn对照验证
    # --------------------------------------

    sklearn_results = []

    configurations = [

        ("Original-Word", original, "tokens"),

        ("Deduplicated-Word", deduplicated, "tokens"),

        ("Clean-Word", clean, "tokens"),

        ("Original-Char", original, "characters"),

        ("Clean-Char", clean, "characters")

    ]

    for name, samples, feature in configurations:

        result = compare_with_sklearn(

            name,

            samples,

            test,

            feature

        )

        sklearn_results.append(result)

    save_json(
        sklearn_results,
        "sklearn_comparison.json"
    )

    # --------------------------------------
    # 实验06-B：平滑参数优化
    # --------------------------------------

    search_results = []

    tuned_results = []

    for name, samples in [

        ("Original-Word", original),

        ("Clean-Word", clean)

    ]:

        search, result = tune_alpha(

            name,

            samples,

            dev,

            test

        )

        search_results.extend(search)

        tuned_results.append(result)

    save_json(
        search_results,
        "alpha_search.json"
    )

    save_csv(
        search_results,
        "alpha_search.csv"
    )

    save_json(
        tuned_results,
        "tuned_nb_results.json"
    )

    # --------------------------------------
    # 实验06-C：重复测试子集
    # --------------------------------------

    seen_test, unseen_test, split_stats = (
        split_test_by_overlap(
            original,
            test
        )
    )

    overlap_results = []

    for name, samples in [

        ("Original-Word", original),

        ("Deduplicated-Word", deduplicated),

        ("Clean-Word", clean)

    ]:

        results = evaluate_overlap(

            name,

            samples,

            seen_test,

            unseen_test

        )

        overlap_results.extend(results)

    save_json(
        split_stats,
        "test_overlap_statistics.json"
    )

    save_json(
        overlap_results,
        "overlap_evaluation.json"
    )

    save_csv(
        overlap_results,
        "overlap_evaluation.csv"
    )

    # --------------------------------------
    # 一致性验证
    # --------------------------------------

    assert len(sklearn_results) == 5

    assert len(search_results) == 22

    assert len(tuned_results) == 2

    assert len(overlap_results) == 6

    assert split_stats["seen_unique_texts"] == 330

    baseline_path = (

        CLASSIFICATION_DIR / "nb_results.json"

    )

    with open(
        baseline_path,
        encoding="utf-8"
    ) as f:

        baseline = json.load(f)

    # 确保参考实验与之前五组实验一致

    for index, result in enumerate(
        sklearn_results,
        start=1
    ):

        expected = baseline[
            f"NB-{index:02d}"
        ]["metrics"]

        actual = result["custom_metrics"]

        for metric in [

            "accuracy",

            "precision",

            "recall",

            "f1"

        ]:

            assert math.isclose(

                actual[metric],

                expected[metric],

                rel_tol=1e-10

            )

    # 验证重复子集的混淆矩阵可以还原
    # 全测试集的混淆矩阵

    for index in range(3):

        first = overlap_results[index * 2]

        second = overlap_results[index * 2 + 1]

        expected = baseline[
            f"NB-{index + 1:02d}"
        ]["metrics"]

        for key in ["tp", "tn", "fp", "fn"]:

            assert (

                first[key] + second[key]

                == expected[key]

            )

    print("\n全部一致性检查通过！")

    # --------------------------------------
    # 综合结果
    # --------------------------------------

    print("\n===== sklearn验证汇总 =====")

    for result in sklearn_results:

        print(

            f'{result["name"]:<22} | '

            f'预测一致率：'

            f'{result["prediction_agreement"]:.4%}'

        )

    print("\n===== 平滑参数优化汇总 =====")

    for result in tuned_results:

        print(

            f'{result["experiment"]:<22} | '

            f'最佳alpha={result["best_alpha"]:g} | '

            f'优化前F1='
            f'{result["baseline_test"]["f1"]:.4%} | '

            f'优化后F1='
            f'{result["tuned_test"]["f1"]:.4%}'

        )

    print("\n===== 重复数据影响汇总 =====")

    for result in overlap_results:

        print(

            f'{result["experiment"]:<22} | '

            f'{result["subset"]:<8} | '

            f'样本数={result["test_samples"]:<5} | '

            f'Accuracy={result["accuracy"]:.4%} | '

            f'F1={result["f1"]:.4%}'

        )

    print("\n结果保存路径：")

    print(OUTPUT_DIR)

    print("\n" + "=" * 60)

    print("分类对照实验完成！")

    print("=" * 60)


if __name__ == "__main__":

    main()
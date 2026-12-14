import csv
import json
import time

from pathlib import Path

from naive_bayes import MultinomialNaiveBayes
from classification_metrics import evaluate_classification


# ==========================================
# 1. 路径配置
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

RESULT_DIR = BASE_DIR / "results"

PROCESSED_DIR = RESULT_DIR / "processed"

OUTPUT_DIR = RESULT_DIR / "classification"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

ALPHA = 1.0


# ==========================================
# 2. 数据读取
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


# ==========================================
# 3. 测试集特征覆盖率
# ==========================================

def feature_coverage(model, documents):

    total_features = 0
    unknown_features = 0
    all_unknown_documents = 0

    for tokens in documents:

        total_features += len(tokens)

        unknown = sum(

            word not in model.vocabulary

            for word in tokens

        )

        unknown_features += unknown

        if unknown == len(tokens):

            all_unknown_documents += 1

    unknown_rate = (

        unknown_features / total_features

        if total_features else 0

    )

    return {

        "total_features": total_features,

        "unknown_features": unknown_features,

        "unknown_rate": unknown_rate,

        "coverage_rate": 1 - unknown_rate,

        "all_unknown_documents": all_unknown_documents

    }


# ==========================================
# 4. 单组实验
# ==========================================

def run_experiment(

    experiment_id,

    description,

    train_samples,

    test_samples,

    feature_name

):

    print(f"\n===== {experiment_id} =====")

    print(description)

    train_documents = [

        sample[feature_name]

        for sample in train_samples

    ]

    train_labels = [

        sample["label"]

        for sample in train_samples

    ]

    test_documents = [

        sample[feature_name]

        for sample in test_samples

    ]

    test_labels = [

        sample["label"]

        for sample in test_samples

    ]

    # --------------------------------------
    # 模型训练
    # --------------------------------------

    model = MultinomialNaiveBayes(
        alpha=ALPHA
    )

    start = time.perf_counter()

    model.fit(

        train_documents,

        train_labels

    )

    training_seconds = (
        time.perf_counter() - start
    )

    # --------------------------------------
    # 模型预测
    # --------------------------------------

    start = time.perf_counter()

    predictions = model.predict(
        test_documents
    )

    prediction_seconds = (
        time.perf_counter() - start
    )

    # --------------------------------------
    # 评价指标
    # --------------------------------------

    metrics = evaluate_classification(

        test_labels,

        predictions

    )

    coverage = feature_coverage(

        model,

        test_documents

    )

    model_statistics = model.statistics()

    # --------------------------------------
    # 保存逐条预测结果
    # --------------------------------------

    prediction_records = []

    for sample, prediction in zip(

        test_samples,

        predictions

    ):

        probabilities = model.predict_proba_one(
            sample[feature_name]
        )

        prediction_records.append({

            "id": sample["id"],

            "true_label": sample["label"],

            "predicted_label": prediction,

            "probability_negative": probabilities[0],

            "probability_positive": probabilities[1],

            "correct": sample["label"] == prediction

        })

    save_json(

        prediction_records,

        f"{experiment_id}_predictions.json"

    )

    # --------------------------------------
    # 保存汇总统计
    # --------------------------------------

    result = {

        "experiment_id": experiment_id,

        "description": description,

        "feature": feature_name,

        "train_samples": len(train_samples),

        "test_samples": len(test_samples),

        "model_statistics": model_statistics,

        "metrics": metrics,

        "feature_coverage": coverage,

        "training_seconds": training_seconds,

        "prediction_seconds": prediction_seconds

    }

    print("训练样本数：", len(train_samples))

    print("测试样本数：", len(test_samples))

    print("词表大小：", len(model.vocabulary))

    print("类别先验概率：", model_statistics["class_prior"])

    print("\n混淆矩阵：")

    print(metrics["confusion_matrix"][0])

    print(metrics["confusion_matrix"][1])

    print("\n分类性能：")

    print(f'Accuracy: {metrics["accuracy"]:.4%}')

    print(f'Precision: {metrics["precision"]:.4%}')

    print(f'Recall: {metrics["recall"]:.4%}')

    print(f'F1: {metrics["f1"]:.4%}')

    print(f'特征覆盖率：{coverage["coverage_rate"]:.4%}')

    print(

        "全部特征未知的评论数：",

        coverage["all_unknown_documents"]

    )

    print(f"训练耗时：{training_seconds:.6f} 秒")

    print(f"预测耗时：{prediction_seconds:.6f} 秒")

    return result


# ==========================================
# 5. 保存CSV
# ==========================================

def save_results_csv(results):

    columns = [

        "experiment_id",

        "description",

        "feature",

        "train_samples",

        "test_samples",

        "vocabulary_size",

        "alpha",

        "tp",

        "tn",

        "fp",

        "fn",

        "accuracy",

        "precision",

        "recall",

        "f1",

        "coverage_rate",

        "unknown_rate",

        "training_seconds",

        "prediction_seconds"

    ]

    with open(

        OUTPUT_DIR / "nb_results.csv",

        "w",

        encoding="utf-8-sig",

        newline=""

    ) as f:

        writer = csv.DictWriter(

            f,

            fieldnames=columns,

            extrasaction="ignore"

        )

        writer.writeheader()

        for result in results.values():

            model = result["model_statistics"]

            coverage = result["feature_coverage"]

            writer.writerow({

                **result,

                **result["metrics"],

                "vocabulary_size": model["vocabulary_size"],

                "alpha": model["alpha"],

                "coverage_rate": coverage["coverage_rate"],

                "unknown_rate": coverage["unknown_rate"]

            })


# ==========================================
# 6. 主程序
# ==========================================

def main():

    print("=" * 60)

    print("自然语言处理作业二：朴素贝叶斯分类")

    print("=" * 60)

    original = load_dataset(
        "train_original.json"
    )

    deduplicated = load_dataset(
        "train_deduplicated.json"
    )

    clean = load_dataset(
        "train_clean.json"
    )

    test = load_dataset(
        "test.json"
    )

    assert len(original) == 9600

    assert len(deduplicated) == 8225

    assert len(clean) == 7566

    assert len(test) == 1200

    # --------------------------------------
    # 五组实验配置
    # --------------------------------------

    experiments = [

        (

            "NB-01",

            "Original-Word（作业主实验）",

            original,

            "tokens"

        ),

        (

            "NB-02",

            "Deduplicated-Word",

            deduplicated,

            "tokens"

        ),

        (

            "NB-03",

            "Clean-Word",

            clean,

            "tokens"

        ),

        (

            "NB-04",

            "Original-Char",

            original,

            "characters"

        ),

        (

            "NB-05",

            "Clean-Char",

            clean,

            "characters"

        )

    ]

    results = {}

    for experiment_id, description, train, feature in experiments:

        result = run_experiment(

            experiment_id,

            description,

            train,

            test,

            feature

        )

        results[experiment_id] = result

    # --------------------------------------
    # 结果一致性验证
    # --------------------------------------

    for result in results.values():

        metrics = result["metrics"]

        assert metrics["samples"] == 1200

        assert metrics["positive_samples"] == 608

        assert metrics["negative_samples"] == 592

        assert (

            metrics["tp"]

            + metrics["tn"]

            + metrics["fp"]

            + metrics["fn"]

        ) == 1200

        for metric in [

            "accuracy",

            "precision",

            "recall",

            "f1"

        ]:

            assert 0 <= metrics[metric] <= 1

    assert results["NB-01"][

        "model_statistics"

    ]["vocabulary_size"] == 35091

    assert results["NB-02"][

        "model_statistics"

    ]["vocabulary_size"] == 35073

    assert results["NB-03"][

        "model_statistics"

    ]["vocabulary_size"] == 33608

    assert results["NB-01"][

        "feature_coverage"

    ]["unknown_features"] == 2076

    assert results["NB-02"][

        "feature_coverage"

    ]["unknown_features"] == 2079

    assert results["NB-03"][

        "feature_coverage"

    ]["unknown_features"] == 2996

    print("\n全部一致性检查通过！")

    # --------------------------------------
    # 综合性能对比
    # --------------------------------------

    print("\n===== 综合分类性能对比 =====")

    print(

        f'{"ID":<10}'

        f'{"Accuracy":>12}'

        f'{"Precision":>12}'

        f'{"Recall":>12}'

        f'{"F1":>12}'

    )

    for experiment_id, result in results.items():

        metrics = result["metrics"]

        print(

            f'{experiment_id:<10}'

            f'{metrics["accuracy"]:>12.4%}'

            f'{metrics["precision"]:>12.4%}'

            f'{metrics["recall"]:>12.4%}'

            f'{metrics["f1"]:>12.4%}'

        )

    # --------------------------------------
    # 作业必做实验结果
    # --------------------------------------

    required = results["NB-01"]["metrics"]

    print("\n===== 作业要求的核心实验结果 =====")

    print("模型：自主实现多项式朴素贝叶斯")

    print("训练样本：9600")

    print("测试样本：1200")

    print("正向类别：1")

    print(f'Precision: {required["precision"]:.4%}')

    print(f'Recall: {required["recall"]:.4%}')

    print(f'F1: {required["f1"]:.4%}')

    # --------------------------------------
    # 保存结果
    # --------------------------------------

    save_json(

        results,

        "nb_results.json"

    )

    save_results_csv(results)

    print("\n结果保存路径：")

    print(OUTPUT_DIR)

    print("\n" + "=" * 60)

    print("朴素贝叶斯分类实验完成！")

    print("=" * 60)


if __name__ == "__main__":

    main()
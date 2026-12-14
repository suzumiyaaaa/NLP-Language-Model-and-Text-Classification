import json
import csv
import math

from pathlib import Path
from collections import Counter

from naive_bayes import MultinomialNaiveBayes
from classification_metrics import evaluate_classification


BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "results"
PROCESSED_DIR = RESULT_DIR / "processed"

OUTPUT_DIR = (
    RESULT_DIR / "classification" / "analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 1. 数据读取与保存
# ==========================================

def load_json(path):

    with open(path, encoding="utf-8") as f:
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

    with open(
        OUTPUT_DIR / filename,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


# ==========================================
# 2. 训练模型
# ==========================================

def train_model(samples, alpha):

    documents = [
        sample["tokens"]
        for sample in samples
    ]

    labels = [
        sample["label"]
        for sample in samples
    ]

    return MultinomialNaiveBayes(
        alpha=alpha
    ).fit(documents, labels)


# ==========================================
# 3. 词语情感倾向
# ==========================================

def word_score(model, word):

    if word not in model.vocabulary:
        return 0.0

    positive = model.feature_log_prob[1].get(
        word,
        model.default_log_prob[1]
    )

    negative = model.feature_log_prob[0].get(
        word,
        model.default_log_prob[0]
    )

    return positive - negative


# ==========================================
# 4. 单条评论预测解释
# ==========================================

def explain_prediction(model, tokens, top_n=5):

    counts = Counter(tokens)

    contributions = []

    for word, count in counts.items():

        if word not in model.vocabulary:
            continue

        score = word_score(model, word)

        contributions.append({
            "word": word,
            "count": count,
            "word_score": score,
            "contribution": count * score
        })

    positive_words = sorted(

        [
            item for item in contributions
            if item["contribution"] > 0
        ],

        key=lambda item: (
            -item["contribution"],
            item["word"]
        )

    )[:top_n]

    negative_words = sorted(

        [
            item for item in contributions
            if item["contribution"] < 0
        ],

        key=lambda item: (
            item["contribution"],
            item["word"]
        )

    )[:top_n]

    prior_score = (
        model.class_log_prior[1]
        - model.class_log_prior[0]
    )

    total_score = prior_score + sum(
        item["contribution"]
        for item in contributions
    )

    scores = model.joint_log_scores(tokens)

    expected_score = scores[1] - scores[0]

    assert math.isclose(
        total_score,
        expected_score,
        rel_tol=1e-8,
        abs_tol=1e-8
    )

    return {
        "prior_score": prior_score,
        "total_score": total_score,
        "positive_words": positive_words,
        "negative_words": negative_words
    }


# ==========================================
# 5. 生成逐条预测记录
# ==========================================

def generate_records(
    model,
    test_samples,
    original_train_texts
):

    records = []

    for sample in test_samples:

        tokens = sample["tokens"]

        prediction = model.predict_one(tokens)

        probabilities = model.predict_proba_one(
            tokens
        )

        truth = sample["label"]

        unknown_count = sum(
            word not in model.vocabulary
            for word in tokens
        )

        if truth == 1 and prediction == 1:
            error_type = "TP"

        elif truth == 0 and prediction == 0:
            error_type = "TN"

        elif truth == 0 and prediction == 1:
            error_type = "FP"

        else:
            error_type = "FN"

        records.append({

            "id": sample["id"],

            "text": sample["text"],

            "true_label": truth,

            "predicted_label": prediction,

            "correct": truth == prediction,

            "error_type": error_type,

            "confidence": max(
                probabilities.values()
            ),

            "probability_positive": probabilities[1],

            "probability_negative": probabilities[0],

            "token_count": len(tokens),

            "character_count": len(
                sample["characters"]
            ),

            "unknown_tokens": unknown_count,

            "oov_rate": (
                unknown_count / len(tokens)
                if tokens else 0
            ),

            "seen": (
                sample["text"]
                in original_train_texts
            ),

            "explanation": explain_prediction(
                model,
                tokens
            )

        })

    return records


# ==========================================
# 6. 评价预测记录
# ==========================================

def evaluate_records(records):

    if not records:
        return None

    return evaluate_classification(

        [
            item["true_label"]
            for item in records
        ],

        [
            item["predicted_label"]
            for item in records
        ]

    )


# ==========================================
# 7. 分组性能分析
# ==========================================

def analyze_groups(records, group_type):

    if group_type == "length":

        definitions = [

            ("1-20", lambda r:
                r["token_count"] <= 20),

            ("21-50", lambda r:
                20 < r["token_count"] <= 50),

            ("51-100", lambda r:
                50 < r["token_count"] <= 100),

            ("101-200", lambda r:
                100 < r["token_count"] <= 200),

            (">200", lambda r:
                r["token_count"] > 200)

        ]

    elif group_type == "oov":

        definitions = [

            ("0%", lambda r:
                r["oov_rate"] == 0),

            ("0-2%", lambda r:
                0 < r["oov_rate"] <= 0.02),

            ("2-5%", lambda r:
                0.02 < r["oov_rate"] <= 0.05),

            ("5-10%", lambda r:
                0.05 < r["oov_rate"] <= 0.1),

            (">10%", lambda r:
                r["oov_rate"] > 0.1)

        ]

    elif group_type == "confidence":

        definitions = [

            ("0.5-0.7", lambda r:
                0.5 <= r["confidence"] < 0.7),

            ("0.7-0.9", lambda r:
                0.7 <= r["confidence"] < 0.9),

            ("0.9-0.99", lambda r:
                0.9 <= r["confidence"] < 0.99),

            ("0.99-1.0", lambda r:
                0.99 <= r["confidence"] <= 1.0)

        ]

    else:
        raise ValueError(group_type)

    results = []

    for name, condition in definitions:

        subset = [
            item
            for item in records
            if condition(item)
        ]

        metrics = evaluate_records(subset)

        row = {

            "group": name,

            "samples": len(subset),

            "errors": sum(
                not item["correct"]
                for item in subset
            ),

            "accuracy": (
                metrics["accuracy"]
                if metrics else None
            ),

            "precision": (
                metrics["precision"]
                if metrics else None
            ),

            "recall": (
                metrics["recall"]
                if metrics else None
            ),

            "f1": (
                metrics["f1"]
                if metrics else None
            )

        }

        results.append(row)

    assert sum(
        row["samples"] for row in results
    ) == len(records)

    return results


# ==========================================
# 8. 参数优化前后预测变化
# ==========================================

def compare_predictions(baseline, tuned):

    assert len(baseline) == len(tuned)

    corrected = []
    new_errors = []
    unchanged_correct = []
    unchanged_wrong = []

    for before, after in zip(baseline, tuned):

        assert before["id"] == after["id"]

        assert (
            before["true_label"]
            == after["true_label"]
        )

        if not before["correct"] and after["correct"]:
            corrected.append(after["id"])

        elif before["correct"] and not after["correct"]:
            new_errors.append(after["id"])

        elif before["correct"] and after["correct"]:
            unchanged_correct.append(after["id"])

        else:
            unchanged_wrong.append(after["id"])

    result = {

        "corrected_errors": len(corrected),

        "new_errors": len(new_errors),

        "unchanged_correct": len(
            unchanged_correct
        ),

        "unchanged_wrong": len(
            unchanged_wrong
        ),

        "net_corrected_errors": (
            len(corrected) - len(new_errors)
        ),

        "changed_predictions": (
            len(corrected) + len(new_errors)
        ),

        "corrected_ids": corrected,

        "new_error_ids": new_errors

    }

    assert (

        len(corrected)
        + len(new_errors)
        + len(unchanged_correct)
        + len(unchanged_wrong)

    ) == len(baseline)

    return result


# ==========================================
# 9. 高频判别词语
# ==========================================

def analyze_sentiment_words(
    model,
    min_frequency=20,
    top_n=30
):

    rows = []

    for word in model.vocabulary:

        positive_count = (
            model.word_counts[1][word]
        )

        negative_count = (
            model.word_counts[0][word]
        )

        total_count = (
            positive_count + negative_count
        )

        if total_count < min_frequency:
            continue

        score = word_score(model, word)

        rows.append({

            "word": word,

            "positive_count": positive_count,

            "negative_count": negative_count,

            "total_count": total_count,

            "sentiment_score": score

        })

    positive = sorted(

        [
            row for row in rows
            if row["sentiment_score"] > 0
        ],

        key=lambda row: (
            -row["sentiment_score"],
            row["word"]
        )

    )[:top_n]

    negative = sorted(

        [
            row for row in rows
            if row["sentiment_score"] < 0
        ],

        key=lambda row: (
            row["sentiment_score"],
            row["word"]
        )

    )[:top_n]

    return {
        "positive_words": positive,
        "negative_words": negative
    }


# ==========================================
# 10. 错误案例提取
# ==========================================

def extract_error_examples(
    records,
    top_n=10
):

    false_positive = [
        row for row in records
        if row["error_type"] == "FP"
    ]

    false_negative = [
        row for row in records
        if row["error_type"] == "FN"
    ]

    false_positive.sort(
        key=lambda row: -row["confidence"]
    )

    false_negative.sort(
        key=lambda row: -row["confidence"]
    )

    return {

        "false_positive": (
            false_positive[:top_n]
        ),

        "false_negative": (
            false_negative[:top_n]
        )

    }


# ==========================================
# 11. 打印分组结果
# ==========================================

def print_groups(title, results):

    print(f"\n===== {title} =====")

    for row in results:

        accuracy = row["accuracy"]

        accuracy_text = (
            f"{accuracy:.4%}"
            if accuracy is not None
            else "N/A"
        )

        print(

            f'{row["group"]:<12} | '

            f'样本={row["samples"]:<5} | '

            f'错误={row["errors"]:<5} | '

            f'Accuracy={accuracy_text}'

        )


# ==========================================
# 12. 主程序
# ==========================================

def main():

    print("=" * 60)
    print("自然语言处理作业二：错误与解释性分析")
    print("=" * 60)

    original = load_json(
        PROCESSED_DIR / "train_original.json"
    )

    clean = load_json(
        PROCESSED_DIR / "train_clean.json"
    )

    test = load_json(
        PROCESSED_DIR / "test.json"
    )

    tuning = load_json(

        RESULT_DIR

        / "classification"

        / "comparison"

        / "tuned_nb_results.json"

    )

    best_alpha = {

        item["experiment"]: item["best_alpha"]

        for item in tuning

    }

    original_texts = {
        sample["text"]
        for sample in original
    }

    configurations = [

        (
            "Original-Baseline",
            original,
            1.0
        ),

        (
            "Original-Tuned",
            original,
            best_alpha["Original-Word"]
        ),

        (
            "Clean-Baseline",
            clean,
            1.0
        ),

        (
            "Clean-Tuned",
            clean,
            best_alpha["Clean-Word"]
        )

    ]

    all_records = {}
    all_summary = {}
    sentiment_results = {}

    for name, samples, alpha in configurations:

        print(f"\n===== {name} =====")

        print("Alpha:", alpha)

        model = train_model(samples, alpha)

        records = generate_records(

            model,

            test,

            original_texts

        )

        all_records[name] = records

        metrics = evaluate_records(records)

        errors = [
            row for row in records
            if not row["correct"]
        ]

        summary = {

            "alpha": alpha,

            "metrics": metrics,

            "total_errors": len(errors),

            "high_confidence_errors": sum(

                row["confidence"] >= 0.99

                for row in errors

            ),

            "length_groups": analyze_groups(
                records,
                "length"
            ),

            "oov_groups": analyze_groups(
                records,
                "oov"
            ),

            "confidence_groups": analyze_groups(
                records,
                "confidence"
            )

        }

        all_summary[name] = summary

        print(f'Accuracy: {metrics["accuracy"]:.4%}')

        print(f'F1: {metrics["f1"]:.4%}')

        print("错误数:", len(errors))

        print(

            "高置信度错误数:",

            summary["high_confidence_errors"]

        )

        print_groups(

            "评论长度分析",

            summary["length_groups"]

        )

        print_groups(

            "OOV比例分析",

            summary["oov_groups"]

        )

        print_groups(

            "预测置信度分析",

            summary["confidence_groups"]

        )

        save_json(

            extract_error_examples(records),

            f"{name}_error_examples.json"

        )

        save_json(

            records,

            f"{name}_detailed_predictions.json"

        )

        sentiment_results[name] = (
            analyze_sentiment_words(model)
        )

    # --------------------------------------
    # 参数优化前后的预测变化
    # --------------------------------------

    changes = {}

    for name in ["Original", "Clean"]:

        result = compare_predictions(

            all_records[f"{name}-Baseline"],

            all_records[f"{name}-Tuned"]

        )

        changes[name] = result

        print(f"\n===== {name} 参数优化影响 =====")

        for key in [

            "corrected_errors",

            "new_errors",

            "unchanged_correct",

            "unchanged_wrong",

            "net_corrected_errors",

            "changed_predictions"

        ]:

            print(f"{key}: {result[key]}")

    # --------------------------------------
    # 保存分组统计
    # --------------------------------------

    group_rows = []

    for name, summary in all_summary.items():

        for group_type in [

            "length_groups",

            "oov_groups",

            "confidence_groups"

        ]:

            for row in summary[group_type]:

                group_rows.append({

                    "model": name,

                    "group_type": group_type,

                    **row

                })

    save_csv(

        group_rows,

        "group_performance.csv"

    )

    # --------------------------------------
    # 输出情感特征词
    # --------------------------------------

    words = sentiment_results[
        "Original-Tuned"
    ]

    print("\n===== 正向判别词 Top 10 =====")

    for row in words["positive_words"][:10]:

        print(

            f'{row["word"]:<15} '

            f'{row["sentiment_score"]:.6f}'

        )

    print("\n===== 负向判别词 Top 10 =====")

    for row in words["negative_words"][:10]:

        print(

            f'{row["word"]:<15} '

            f'{row["sentiment_score"]:.6f}'

        )

    # --------------------------------------
    # 一致性验证
    # --------------------------------------

    expected_errors = {

        "Original-Baseline": 196,

        "Original-Tuned": 180,

        "Clean-Baseline": 310,

        "Clean-Tuned": 317

    }

    for name, expected in expected_errors.items():

        assert (

            all_summary[name]["total_errors"]

            == expected

        ), f"{name} 错误数量不一致"

    assert (

        changes["Original"]
        ["net_corrected_errors"] == 16

    )

    assert (

        changes["Clean"]
        ["net_corrected_errors"] == -7

    )

    print("\n全部一致性检查通过！")

    # --------------------------------------
    # 保存汇总结果
    # --------------------------------------

    save_json(

        all_summary,

        "error_analysis_summary.json"

    )

    save_json(

        changes,

        "prediction_changes.json"

    )

    save_json(

        sentiment_results,

        "sentiment_words.json"

    )

    print("\n结果保存路径：")

    print(OUTPUT_DIR)

    print("\n" + "=" * 60)

    print("错误与解释性分析完成！")

    print("=" * 60)


if __name__ == "__main__":

    main()
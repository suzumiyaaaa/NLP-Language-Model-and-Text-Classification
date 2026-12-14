import csv
import json
import time

from pathlib import Path

from language_model import (
    UnigramModel,
    BigramModel,
    build_vocabulary,
    evaluate_perplexity
)


# ==========================================
# 1. 路径配置
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"

RESULT_DIR = BASE_DIR / "results"

PROCESSED_DIR = RESULT_DIR / "processed"

LM_DIR = RESULT_DIR / "language_model"

LM_DIR.mkdir(
    parents=True,
    exist_ok=True
)

K = 0.1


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
        LM_DIR / filename,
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
# 3. 检查提供词表
# ==========================================

def compare_provided_vocabulary(train_vocab):

    provided = {

        line.strip()

        for line in (

            DATA_DIR / "vocab.txt"

        ).read_text(

            encoding="utf-8-sig"

        ).splitlines()

        if line.strip()

    }

    intersection = train_vocab & provided

    union = train_vocab | provided

    statistics = {

        "train_vocabulary_size": len(train_vocab),

        "provided_vocabulary_size": len(provided),

        "intersection_size": len(intersection),

        "train_only": len(train_vocab - provided),

        "provided_only": len(provided - train_vocab),

        "identical": train_vocab == provided,

        "jaccard_similarity": (

            len(intersection) / len(union)

            if union else 0

        )

    }

    print("\n===== 提供词表一致性检查 =====")

    for key, value in statistics.items():

        print(f"{key}: {value}")

    save_json(

        statistics,

        "vocabulary_comparison.json"

    )

    return statistics


# ==========================================
# 4. 执行单组语言模型实验
# ==========================================

def run_experiment(
    experiment_id,
    model_class,
    training_documents,
    test_documents,
    vocabulary,
    description,
    vocabulary_source,
    contains_test
):

    print(
        f"\n===== {experiment_id} ====="
    )

    print(description)

    print(
        "训练评论数：",
        len(training_documents)
    )

    print(
        "是否直接使用测试集建模：",
        contains_test
    )

    model = model_class(
        vocabulary,
        k=K
    )

    # 模型训练
    start = time.perf_counter()

    model.fit(training_documents)

    training_seconds = (
        time.perf_counter() - start
    )

    # 困惑度计算
    start = time.perf_counter()

    evaluation = evaluate_perplexity(

        model,

        test_documents

    )

    evaluation_seconds = (
        time.perf_counter() - start
    )

    model_stats = model.statistics()

    result = {

        "experiment_id": experiment_id,

        "description": description,

        "vocabulary_source": vocabulary_source,

        "contains_test": contains_test,

        **model_stats,

        "evaluation": evaluation,

        "training_seconds": training_seconds,

        "evaluation_seconds": evaluation_seconds

    }

    print("模型统计：")

    for key, value in model_stats.items():

        print(f"{key}: {value}")

    print("\n测试集评价：")

    for key, value in evaluation.items():

        if isinstance(value, float):

            print(f"{key}: {value:.6f}")

        else:

            print(f"{key}: {value}")

    print(
        f"训练耗时：{training_seconds:.4f} 秒"
    )

    print(
        f"评价耗时：{evaluation_seconds:.4f} 秒"
    )

    return result


# ==========================================
# 5. 保存CSV
# ==========================================

def save_csv(results):

    columns = [

        "experiment_id",

        "model",

        "description",

        "documents",

        "vocabulary_source",

        "vocabulary_size",

        "contains_test",

        "k",

        "test_documents",

        "test_words",

        "predicted_tokens",

        "unknown_words",

        "unknown_rate",

        "cross_entropy_nats",

        "cross_entropy_bits",

        "perplexity",

        "training_seconds",

        "evaluation_seconds"

    ]

    with open(

        LM_DIR / "lm_results.csv",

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

            evaluation = result["evaluation"]

            row = {

                **result,

                "test_documents": evaluation["documents"],

                "test_words": evaluation["total_words"],

                "predicted_tokens": evaluation[
                    "predicted_tokens"
                ],

                "unknown_words": evaluation[
                    "unknown_words"
                ],

                "unknown_rate": evaluation[
                    "unknown_rate"
                ],

                "cross_entropy_nats": evaluation[
                    "cross_entropy_nats"
                ],

                "cross_entropy_bits": evaluation[
                    "cross_entropy_bits"
                ],

                "perplexity": evaluation[
                    "perplexity"
                ]

            }

            writer.writerow(row)


# ==========================================
# 6. 主程序
# ==========================================

def main():

    print("=" * 60)

    print("自然语言处理作业二：语言模型实验")

    print("=" * 60)

    train = load_documents(
        "train_original.json"
    )

    deduplicated = load_documents(
        "train_deduplicated.json"
    )

    clean = load_documents(
        "train_clean.json"
    )

    dev = load_documents("dev.json")

    test = load_documents("test.json")

    train_dev = train + dev

    all_documents = train + dev + test

    assert len(train) == 9600

    assert len(dev) == 1200

    assert len(test) == 1200

    assert len(all_documents) == 12000

    print("\n===== 数据集信息 =====")

    print("Train:", len(train))

    print("Deduplicated:", len(deduplicated))

    print("Clean:", len(clean))

    print("Dev:", len(dev))

    print("Test:", len(test))

    print("All:", len(all_documents))

    # --------------------------------------
    # 构建词表
    # --------------------------------------

    train_vocab = build_vocabulary(train)

    all_vocab = build_vocabulary(
        all_documents
    )

    print("\n===== 词表信息 =====")

    print(
        "Train词表：",
        len(train_vocab)
    )

    print(
        "All词表：",
        len(all_vocab)
    )

    print("平滑参数 k：", K)

    compare_provided_vocabulary(
        train_vocab
    )

    # --------------------------------------
    # 八组实验配置
    # --------------------------------------

    experiments = [

        (
            "LM-01",
            UnigramModel,
            all_documents,
            all_vocab,
            "全数据 Unigram",
            "All",
            True
        ),

        (
            "LM-02",
            BigramModel,
            all_documents,
            all_vocab,
            "全数据 Bigram（作业必做）",
            "All",
            True
        ),

        (
            "LM-03",
            UnigramModel,
            train,
            train_vocab,
            "Train Unigram",
            "Train",
            False
        ),

        (
            "LM-04",
            BigramModel,
            train,
            train_vocab,
            "Train Bigram",
            "Train",
            False
        ),

        (
            "LM-05",
            BigramModel,
            train_dev,
            train_vocab,
            "Train+Dev Bigram",
            "Train",
            False
        ),

        (
            "LM-06",
            BigramModel,
            all_documents,
            train_vocab,
            "全数据 Bigram，固定Train词表",
            "Train",
            True
        ),

        (
            "LM-07",
            BigramModel,
            deduplicated,
            train_vocab,
            "内部去重 Bigram",
            "Train",
            False
        ),

        (
            "LM-08",
            BigramModel,
            clean,
            train_vocab,
            "跨数据集去重 Bigram",
            "Train",
            False
        )

    ]

    results = {}

    for (

        experiment_id,

        model_class,

        training_documents,

        vocabulary,

        description,

        vocabulary_source,

        contains_test

    ) in experiments:

        result = run_experiment(

            experiment_id,

            model_class,

            training_documents,

            test,

            vocabulary,

            description,

            vocabulary_source,

            contains_test

        )

        results[experiment_id] = result

    # --------------------------------------
    # 测试集评价一致性检查
    # --------------------------------------

    for result in results.values():

        evaluation = result["evaluation"]

        assert evaluation["documents"] == 1200

        assert evaluation["total_words"] == 80017

        assert evaluation["predicted_tokens"] == 81217

    print("\n测试集评价一致性检查通过！")

    # --------------------------------------
    # 综合结果
    # --------------------------------------

    print("\n===== 综合语言模型性能对比 =====")

    print(

        f'{"ID":<10}'

        f'{"Model":<12}'

        f'{"Train":>10}'

        f'{"Vocab":>10}'

        f'{"OOV":>12}'

        f'{"PPL":>14}'

    )

    for experiment_id, result in results.items():

        evaluation = result["evaluation"]

        print(

            f'{experiment_id:<10}'

            f'{result["model"]:<12}'

            f'{result["documents"]:>10}'

            f'{result["vocabulary_size"]:>10}'

            f'{evaluation["unknown_rate"]:>12.4%}'

            f'{evaluation["perplexity"]:>14.4f}'

        )

    # --------------------------------------
    # 作业核心结果
    # --------------------------------------

    required = results["LM-02"]

    print("\n===== 作业要求的核心实验结果 =====")

    print("模型：Bigram")

    print("训练数据：Train + Dev + Test")

    print("训练评论数：12000")

    print("测试评论数：1200")

    print(f"平滑参数：{K}")

    print(

        "测试集困惑度："

        f'{required["evaluation"]["perplexity"]:.6f}'

    )

    # --------------------------------------
    # 保存结果
    # --------------------------------------

    save_json(

        results,

        "lm_results.json"

    )

    save_csv(results)

    print("\n结果保存路径：")

    print(LM_DIR)

    print("\n" + "=" * 60)

    print("语言模型实验完成！")

    print("=" * 60)


if __name__ == "__main__":

    main()
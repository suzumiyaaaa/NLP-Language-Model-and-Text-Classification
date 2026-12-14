import csv
import json
from pathlib import Path
from collections import Counter

# ==========================================
# 1. 路径配置
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULT_DIR = BASE_DIR / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

DATA_FILES = {
    "train": "train.tsv",
    "dev": "dev.tsv",
    "test": "test.tsv"
}

# ==========================================
# 2. 读取 TSV 数据
# ==========================================

def load_dataset(filename):

    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(path)

    samples = []
    invalid_rows = []

    with open(
        path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(
            f,
            delimiter="\t",
            quoting=csv.QUOTE_NONE
        )

        if reader.fieldnames != ["label", "text_a"]:
            raise ValueError(
                f"文件字段异常：{reader.fieldnames}"
            )

        for row in reader:

            line_number = reader.line_num

            label = (row.get("label") or "").strip()
            text = row.get("text_a") or ""

            if (
                label not in {"0", "1"}
                or not text.strip()
                or None in row
            ):

                invalid_rows.append(line_number)
                continue

            samples.append({
                "label": int(label),
                "text": text
            })

    expected_counts = {
        "train.tsv": 9600,
        "dev.tsv": 1200,
        "test.tsv": 1200
    }

    expected = expected_counts.get(filename)

    if expected is not None and len(samples) != expected:

        raise ValueError(
            f"{filename} 样本数量异常："
            f"预期 {expected}，"
            f"实际 {len(samples)}，"
            f"异常记录 {len(invalid_rows)}"
        )

    return samples, invalid_rows


# ==========================================
# 3. 数据集统计
# ==========================================

def analyze_dataset(name, samples, invalid_rows):

    if not samples:
        raise ValueError(f"{name} 数据集为空")

    labels = Counter(
        item["label"]
        for item in samples
    )

    texts = [
        item["text"]
        for item in samples
    ]

    lengths = [
        len(text)
        for text in texts
    ]

    text_counter = Counter(texts)

    text_labels = {}

    for item in samples:

        text_labels.setdefault(
            item["text"],
            set()
        ).add(item["label"])

    statistics = {
        "samples": len(samples),
        "positive": labels[1],
        "negative": labels[0],
        "positive_rate": labels[1] / len(samples),
        "negative_rate": labels[0] / len(samples),

        "total_characters": sum(lengths),
        "min_length": min(lengths),
        "max_length": max(lengths),
        "mean_length": sum(lengths) / len(lengths),

        "unique_texts": len(text_counter),

        "duplicate_samples": (
            len(samples) - len(text_counter)
        ),

        "conflicting_label_texts": sum(
            len(v) > 1
            for v in text_labels.values()
        ),

        "invalid_rows": len(invalid_rows)
    }

    print(f"\n===== {name} 数据集 =====")

    for key, value in statistics.items():

        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    print("\n前3条评论示例：")

    for item in samples[:3]:

        print(
            f'标签={item["label"]} | '
            f'{item["text"][:150]}'
        )

    return statistics


# ==========================================
# 4. 检查跨数据集重复文本
# ==========================================

def analyze_overlap(datasets):

    train_texts = {
        item["text"]
        for item in datasets["train"]
    }

    dev_texts = {
        item["text"]
        for item in datasets["dev"]
    }

    test_texts = {
        item["text"]
        for item in datasets["test"]
    }

    overlap = {

        "train_dev": len(
            train_texts & dev_texts
        ),

        "train_test": len(
            train_texts & test_texts
        ),

        "dev_test": len(
            dev_texts & test_texts
        ),

        "all_three": len(
            train_texts
            & dev_texts
            & test_texts
        )
    }

    print("\n===== 跨数据集重复文本检查 =====")

    for key, value in overlap.items():
        print(f"{key}: {value}")

    return overlap


# ==========================================
# 5. 词表检查
# ==========================================

def analyze_vocabulary():

    path = DATA_DIR / "vocab.txt"

    lines = path.read_text(
        encoding="utf-8-sig"
    ).splitlines()

    words = [
        line.strip()
        for line in lines
        if line.strip()
    ]

    if not words:
        raise ValueError("词表为空")

    unique_words = set(words)

    lengths = Counter(
        len(word)
        for word in unique_words
    )

    statistics = {

        "total_lines": len(lines),

        "nonempty_words": len(words),

        "unique_words": len(unique_words),

        "empty_lines": len(lines) - len(words),

        "duplicate_words": (
            len(words) - len(unique_words)
        ),

        "max_word_length": max(
            map(len, unique_words)
        ),

        "word_length_distribution": dict(
            sorted(lengths.items())
        )
    }

    print("\n===== 词表统计 =====")

    for key, value in statistics.items():
        print(f"{key}: {value}")

    print("\n前20个词语：")
    print(words[:20])

    print("\n最长的10个词语：")

    longest_words = sorted(
        unique_words,
        key=lambda word: (-len(word), word)
    )[:10]

    for word in longest_words:
        print(f"{len(word)}: {word}")

    return statistics


# ==========================================
# 6. 主程序
# ==========================================

def main():

    print("=" * 60)
    print("自然语言处理作业二：数据集检查")
    print("=" * 60)

    datasets = {}
    statistics = {}

    for name, filename in DATA_FILES.items():

        samples, invalid_rows = load_dataset(
            filename
        )

        datasets[name] = samples

        statistics[name] = analyze_dataset(
            name,
            samples,
            invalid_rows
        )

    # 跨数据集重复文本检查

    statistics["overlap"] = analyze_overlap(
        datasets
    )

    # 词表检查

    statistics["vocabulary"] = (
        analyze_vocabulary()
    )

    # 整体统计

    all_samples = [

        item

        for samples in datasets.values()

        for item in samples
    ]

    labels = Counter(
        item["label"]
        for item in all_samples
    )

    statistics["total"] = {

        "samples": len(all_samples),

        "positive": labels[1],

        "negative": labels[0]
    }

    print("\n===== 数据集总体统计 =====")

    for key, value in statistics["total"].items():
        print(f"{key}: {value}")

    # 保存实验结果

    output_path = RESULT_DIR / "statistics.json"

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            statistics,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n统计结果保存至：")
    print(output_path)

    print("\n" + "=" * 60)
    print("数据集检查完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
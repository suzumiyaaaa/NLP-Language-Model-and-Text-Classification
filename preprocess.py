import csv
import re
import json
import unicodedata
import hashlib

import jieba

from pathlib import Path
from collections import Counter, defaultdict
from functools import lru_cache
from tqdm import tqdm


# ==========================================
# 1. 路径配置
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULT_DIR = BASE_DIR / "results"
PROCESSED_DIR = RESULT_DIR / "processed"

PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)

DATA_FILES = {
    "train": "train.tsv",
    "dev": "dev.tsv",
    "test": "test.tsv"
}

EXPECTED_COUNTS = {
    "train.tsv": 9600,
    "dev.tsv": 1200,
    "test.tsv": 1200
}


# ==========================================
# 2. JSON 保存函数
# ==========================================

def save_json(data, filename):

    path = PROCESSED_DIR / filename

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2
        )

    print(f"已保存：{filename}")


# ==========================================
# 3. 文本标准化
# ==========================================

def normalize_text(text):

    # Unicode NFC 标准化
    text = unicodedata.normalize(
        "NFC",
        text
    )

    # 将连续空白字符合并成一个空格
    text = re.sub(
        r"\s+",
        " ",
        text
    )

    # 去除首尾空白
    return text.strip()


# ==========================================
# 4. 生成文本指纹
# ==========================================

def text_hash(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


# ==========================================
# 5. 正确读取 TSV 文件
# ==========================================

def load_dataset(filename):

    path = DATA_DIR / filename

    samples = []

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

        if reader.fieldnames != [
            "label",
            "text_a"
        ]:

            raise ValueError(
                f"字段异常：{reader.fieldnames}"
            )

        for row in reader:

            label = (
                row.get("label") or ""
            ).strip()

            raw_text = (
                row.get("text_a") or ""
            )

            text = normalize_text(raw_text)

            if (
                label not in {"0", "1"}
                or not text
                or None in row
            ):

                raise ValueError(
                    f"{filename} 第"
                    f"{reader.line_num}行异常"
                )

            samples.append({

                "id": (
                    f"{Path(filename).stem}_"
                    f"{len(samples) + 1:05d}"
                ),

                "label": int(label),

                "text": text,

                "hash": text_hash(text)

            })

    expected = EXPECTED_COUNTS[filename]

    if len(samples) != expected:

        raise ValueError(
            f"{filename} 样本数异常："
            f"{len(samples)} != {expected}"
        )

    return samples


# ==========================================
# 6. 数据集统计
# ==========================================

def dataset_statistics(samples):

    labels = Counter(
        sample["label"]
        for sample in samples
    )

    unique_texts = {
        sample["text"]
        for sample in samples
    }

    return {

        "samples": len(samples),

        "positive": labels[1],

        "negative": labels[0],

        "unique_texts": len(unique_texts),

        "duplicate_samples": (
            len(samples) - len(unique_texts)
        )

    }


# ==========================================
# 7. 去除内部重复和冲突标签
# ==========================================

def deduplicate_training(samples):

    groups = defaultdict(list)

    for sample in samples:

        groups[sample["text"]].append(
            sample
        )

    deduplicated = []

    conflicting_texts = 0
    conflicting_samples = 0
    removed_duplicates = 0

    for text, group in groups.items():

        labels = {
            sample["label"]
            for sample in group
        }

        # 同一文本具有不同标签：
        # 排除整个冲突组
        if len(labels) > 1:

            conflicting_texts += 1

            conflicting_samples += len(group)

            continue

        # 相同文本、相同标签：
        # 仅保留第一条
        deduplicated.append(group[0])

        removed_duplicates += (
            len(group) - 1
        )

    statistics = {

        "original_samples": len(samples),

        "conflicting_texts": conflicting_texts,

        "removed_conflicting_samples": (
            conflicting_samples
        ),

        "removed_duplicate_samples": (
            removed_duplicates
        ),

        "remaining_samples": len(deduplicated)

    }

    assert (

        len(samples)

        == len(deduplicated)

        + conflicting_samples

        + removed_duplicates

    )

    return deduplicated, statistics


# ==========================================
# 8. 排除跨数据集重复文本
# ==========================================

def remove_cross_split_overlap(
    train_samples,
    dev_samples,
    test_samples
):

    dev_texts = {
        sample["text"]
        for sample in dev_samples
    }

    test_texts = {
        sample["text"]
        for sample in test_samples
    }

    excluded_texts = (
        dev_texts | test_texts
    )

    clean_train = []

    removed = []

    for sample in train_samples:

        if sample["text"] in excluded_texts:

            removed.append(sample)

        else:

            clean_train.append(sample)

    clean_texts = {
        sample["text"]
        for sample in clean_train
    }

    # 验证清洗后的训练集不再与
    # 开发集或测试集存在相同文本
    assert not (
        clean_texts & dev_texts
    )

    assert not (
        clean_texts & test_texts
    )

    statistics = {

        "before": len(train_samples),

        "removed_cross_split_samples": (
            len(removed)
        ),

        "remaining_samples": (
            len(clean_train)
        ),

        "remaining_train_dev_overlap": 0,

        "remaining_train_test_overlap": 0

    }

    assert (
        len(train_samples)
        == len(clean_train) + len(removed)
    )

    return clean_train, statistics


# ==========================================
# 9. 中文分词
# ==========================================

@lru_cache(maxsize=20000)
def tokenize(text):

    tokens = tuple(

        word

        for word in jieba.lcut(
            text,
            cut_all=False,
            HMM=True
        )

        if word.strip()

    )

    if not tokens:

        raise ValueError(
            "分词结果为空"
        )

    # 验证除空白字符之外，
    # 分词没有丢失任何文本内容
    original = re.sub(
        r"\s+",
        "",
        text
    )

    restored = "".join(tokens)

    restored = re.sub(
        r"\s+",
        "",
        restored
    )

    assert original == restored

    return tokens


# ==========================================
# 10. 批量分词
# ==========================================

def tokenize_dataset(name, samples):

    processed = []

    print(f"\n开始处理：{name}")

    for sample in tqdm(
        samples,
        desc=name
    ):

        tokens = list(
            tokenize(sample["text"])
        )

        characters = [

            char

            for char in sample["text"]

            if not char.isspace()

        ]

        processed.append({

            **sample,

            "tokens": tokens,

            "characters": characters

        })

    return processed


# ==========================================
# 11. 构建词频词典
# ==========================================

def build_vocabulary(samples):

    vocabulary = Counter()

    for sample in samples:

        vocabulary.update(
            sample["tokens"]
        )

    return vocabulary


# ==========================================
# 12. 分词结果统计
# ==========================================

def token_statistics(samples):

    token_counts = [

        len(sample["tokens"])

        for sample in samples

    ]

    vocabulary = build_vocabulary(
        samples
    )

    return {

        "samples": len(samples),

        "total_tokens": sum(token_counts),

        "unique_tokens": len(vocabulary),

        "min_tokens": min(token_counts),

        "max_tokens": max(token_counts),

        "mean_tokens": (
            sum(token_counts) / len(samples)
        )

    }


# ==========================================
# 13. OOV 与词表覆盖率
# ==========================================

def vocabulary_coverage(
    samples,
    vocabulary
):

    vocabulary = set(vocabulary)

    total_tokens = 0
    oov_tokens = 0

    oov_counter = Counter()

    for sample in samples:

        for token in sample["tokens"]:

            total_tokens += 1

            if token not in vocabulary:

                oov_tokens += 1

                oov_counter[token] += 1

    oov_rate = (
        oov_tokens / total_tokens
        if total_tokens
        else 0
    )

    return {

        "total_tokens": total_tokens,

        "oov_tokens": oov_tokens,

        "oov_types": len(oov_counter),

        "oov_rate": oov_rate,

        "coverage_rate": 1 - oov_rate,

        "top_oov": oov_counter.most_common(20)

    }


# ==========================================
# 14. 单元测试
# ==========================================

def run_unit_tests():

    print("\n===== 预处理单元测试 =====")

    assert normalize_text(
        "  酒店   服务很好  "
    ) == "酒店 服务很好"

    print("测试1：空白字符处理，通过")

    assert normalize_text(
        "非常不好！！！"
    ) == "非常不好！！！"

    print("测试2：保留标点及否定词，通过")

    assert text_hash(
        "酒店很好"
    ) == text_hash(
        "酒店很好"
    )

    print("测试3：文本指纹，通过")

    # 测试重复数据和标签冲突
    samples = [

        {"text": "酒店很好", "label": 1},

        {"text": "酒店很好", "label": 1},

        {"text": "一般", "label": 1},

        {"text": "一般", "label": 0}

    ]

    cleaned, stats = deduplicate_training(
        samples
    )

    assert len(cleaned) == 1

    assert stats[
        "removed_duplicate_samples"
    ] == 1

    assert stats[
        "removed_conflicting_samples"
    ] == 2

    print("测试4：重复样本及标签冲突，通过")

    train = [

        {"text": "满意", "label": 1},

        {"text": "不满意", "label": 0}

    ]

    dev = [

        {"text": "满意", "label": 1}

    ]

    test = []

    cleaned, _ = remove_cross_split_overlap(
        train,
        dev,
        test
    )

    assert len(cleaned) == 1

    assert cleaned[0]["text"] == "不满意"

    print("测试5：跨数据集去重，通过")

    tokens = tokenize(
        "这家酒店 服务很好！"
    )

    assert "".join(tokens) == (
        "这家酒店服务很好！"
    )

    print("测试6：分词文本完整性，通过")

    print("全部单元测试通过！")


# ==========================================
# 15. 打印统计信息
# ==========================================

def print_statistics(name, statistics):

    print(f"\n===== {name} =====")

    for key, value in statistics.items():

        if isinstance(value, float):

            print(f"{key}: {value:.6f}")

        else:

            print(f"{key}: {value}")


# ==========================================
# 16. 主程序
# ==========================================

def main():

    print("=" * 60)
    print("自然语言处理作业二：文本预处理")
    print("=" * 60)

    print("jieba版本：", jieba.__version__)

    jieba.initialize()

    run_unit_tests()

    # --------------------------------------
    # 读取原始数据
    # --------------------------------------

    datasets = {

        name: load_dataset(filename)

        for name, filename in DATA_FILES.items()

    }

    train_original = datasets["train"]
    dev = datasets["dev"]
    test = datasets["test"]

    # --------------------------------------
    # 内部去重及冲突标签处理
    # --------------------------------------

    train_deduplicated, dedup_stats = (
        deduplicate_training(
            train_original
        )
    )

    print_statistics(
        "训练集内部去重",
        dedup_stats
    )

    # --------------------------------------
    # 跨数据集去重
    # --------------------------------------

    train_clean, overlap_stats = (
        remove_cross_split_overlap(

            train_deduplicated,

            dev,

            test

        )
    )

    print_statistics(
        "跨数据集去重",
        overlap_stats
    )

    # --------------------------------------
    # 构建五套数据
    # --------------------------------------

    versions = {

        "train_original": train_original,

        "train_deduplicated": (
            train_deduplicated
        ),

        "train_clean": train_clean,

        "dev": dev,

        "test": test

    }

    statistics = {}

    processed = {}

    # --------------------------------------
    # 分词及数据保存
    # --------------------------------------

    for name, samples in versions.items():

        data = tokenize_dataset(
            name,
            samples
        )

        processed[name] = data

        statistics[name] = {

            **dataset_statistics(samples),

            **token_statistics(data)

        }

        print_statistics(

            name + " 数据统计",

            statistics[name]

        )

        save_json(
            data,
            name + ".json"
        )

    # --------------------------------------
    # 构建三个训练集词表
    # --------------------------------------

    vocabulary_original = build_vocabulary(

        processed["train_original"]

    )

    vocabulary_deduplicated = build_vocabulary(

        processed["train_deduplicated"]

    )

    vocabulary_clean = build_vocabulary(

        processed["train_clean"]

    )

    vocabularies = {

        "vocabulary_original": (
            vocabulary_original
        ),

        "vocabulary_deduplicated": (
            vocabulary_deduplicated
        ),

        "vocabulary_clean": (
            vocabulary_clean
        )

    }

    for name, vocabulary in vocabularies.items():

        save_json(
            dict(vocabulary),
            name + ".json"
        )

        print(f"{name}: {len(vocabulary)}")

    # --------------------------------------
    # 读取老师提供的词表
    # --------------------------------------

    provided_vocabulary = {

        line.strip()

        for line in (

            DATA_DIR / "vocab.txt"

        ).read_text(

            encoding="utf-8-sig"

        ).splitlines()

        if line.strip()

    }

    assert len(provided_vocabulary) == 35091

    # --------------------------------------
    # 统计测试集词表覆盖率
    # --------------------------------------

    coverage = {}

    reference_vocabularies = {

        **vocabularies,

        "provided_vocabulary": (
            provided_vocabulary
        )

    }

    for name, vocabulary in (
        reference_vocabularies.items()
    ):

        result = vocabulary_coverage(

            processed["test"],

            vocabulary

        )

        coverage[name] = result

        print(f"\n===== {name} =====")

        print(
            "测试集总词次：",
            result["total_tokens"]
        )

        print(
            "未登录词次：",
            result["oov_tokens"]
        )

        print(
            "未登录词种类：",
            result["oov_types"]
        )

        print(
            f'覆盖率：'
            f'{result["coverage_rate"]:.4%}'
        )

    # --------------------------------------
    # 分词示例
    # --------------------------------------

    print("\n===== 分词示例 =====")

    for sample in processed[
        "train_original"
    ][:3]:

        print("\n标签：", sample["label"])

        print("原始文本：")

        print(sample["text"])

        print("词级分词：")

        print(
            " / ".join(sample["tokens"])
        )

        print("字级序列（前50个）：")

        print(

            " / ".join(

                sample["characters"][:50]

            )

        )

    # --------------------------------------
    # 最终一致性检查
    # --------------------------------------

    assert len(processed["train_original"]) == 9600

    assert len(processed["dev"]) == 1200

    assert len(processed["test"]) == 1200

    assert (

        set(vocabulary_clean)

        <= set(vocabulary_deduplicated)

        <= set(vocabulary_original)

    )

    print("\n全部数据一致性检查通过！")

    # --------------------------------------
    # 保存统计结果
    # --------------------------------------

    statistics["deduplication"] = dedup_stats

    statistics["cross_split_overlap"] = (
        overlap_stats
    )

    statistics["vocabulary_coverage"] = (
        coverage
    )

    statistics["provided_vocabulary_size"] = (
        len(provided_vocabulary)
    )

    statistics["preprocessing_config"] = {

        "unicode_normalization": "NFC",

        "normalize_whitespace": True,

        "remove_punctuation": False,

        "remove_stopwords": False,

        "segmentation": "jieba",

        "jieba_version": jieba.__version__,

        "hmm": True

    }

    save_json(

        statistics,

        "preprocess_statistics.json"

    )

    print("\n分词缓存统计：")

    print(tokenize.cache_info())

    print("\n结果保存路径：")

    print(PROCESSED_DIR)

    print("\n" + "=" * 60)
    print("文本预处理完成！")
    print("=" * 60)


if __name__ == "__main__":

    main()
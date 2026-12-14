import math

from language_model import (
    BOS,
    EOS,
    UNK,
    UnigramModel,
    BigramModel,
    build_vocabulary,
    evaluate_perplexity
)


def main():

    print("=" * 60)

    print("语言模型单元测试")

    print("=" * 60)

    documents = [

        ["酒店", "很好"],

        ["酒店", "很好"],

        ["酒店", "不好"]

    ]

    vocabulary = build_vocabulary(documents)

    unigram = UnigramModel(
        vocabulary,
        k=1.0
    ).fit(documents)

    bigram = BigramModel(
        vocabulary,
        k=1.0
    ).fit(documents)

    # 测试1：词表大小
    assert len(vocabulary) == 3

    assert unigram.vocab_size == 5

    print("测试1：词表大小，通过")

    # 测试2：Unigram词频统计
    assert unigram.word_counts["酒店"] == 3

    assert unigram.word_counts["很好"] == 2

    assert unigram.word_counts["不好"] == 1

    assert unigram.word_counts[EOS] == 3

    assert unigram.total_tokens == 9

    print("测试2：Unigram词频统计，通过")

    # 测试3：Bigram词频统计
    assert bigram.bigram_counts[
        (BOS, "酒店")
    ] == 3

    assert bigram.bigram_counts[
        ("酒店", "很好")
    ] == 2

    assert bigram.context_counts[
        "酒店"
    ] == 3

    assert bigram.total_bigrams == 9

    print("测试3：Bigram词频统计，通过")

    # 测试4：Unigram概率
    # P(酒店) = (3+1)/(9+5)

    expected = 4 / 14

    actual = unigram.probability("酒店")

    assert math.isclose(
        actual,
        expected,
        rel_tol=1e-10
    )

    print("测试4：Unigram概率公式，通过")

    # 测试5：Bigram概率
    # P(很好|酒店) = (2+1)/(3+5)

    expected = 3 / 8

    actual = bigram.probability(
        "酒店",
        "很好"
    )

    assert math.isclose(
        actual,
        expected,
        rel_tol=1e-10
    )

    print("测试5：Bigram概率公式，通过")

    # 测试6：Unigram概率归一化
    probability_sum = sum(

        unigram.probability(word)

        for word in unigram.output_vocabulary

    )

    assert math.isclose(
        probability_sum,
        1.0,
        rel_tol=1e-10
    )

    print("测试6：Unigram概率归一化，通过")

    # 测试7：Bigram条件概率归一化
    contexts = [
        BOS,
        "酒店",
        "很好",
        "不好",
        UNK
    ]

    for previous in contexts:

        probability_sum = sum(

            bigram.probability(
                previous,
                current
            )

            for current in bigram.output_vocabulary

        )

        assert math.isclose(
            probability_sum,
            1.0,
            rel_tol=1e-10
        )

    print("测试7：Bigram条件概率归一化，通过")

    # 测试8：未知词映射

    assert bigram.encode(
        ["酒店", "未知词"]
    ) == ["酒店", UNK]

    assert bigram.probability(
        "酒店",
        "未知词"
    ) > 0

    print("测试8：未知词处理，通过")

    # 测试9：手工验证困惑度
    #
    # P(酒店|BOS) = 4/8
    # P(很好|酒店) = 3/8
    # P(EOS|很好) = 3/7

    probability = (

        (4 / 8)

        * (3 / 8)

        * (3 / 7)

    )

    expected_ppl = probability ** (-1 / 3)

    result = evaluate_perplexity(

        bigram,

        [["酒店", "很好"]]

    )

    assert result["predicted_tokens"] == 3

    assert math.isclose(

        result["perplexity"],

        expected_ppl,

        rel_tol=1e-10

    )

    print("测试9：困惑度公式，通过")

    print(
        f"手工计算PPL：{expected_ppl:.6f}"
    )

    print(
        f'模型计算PPL：{result["perplexity"]:.6f}'
    )

    # 测试10：未知词困惑度

    result = evaluate_perplexity(

        bigram,

        [["酒店", "未出现过的词"]]

    )

    assert result["unknown_words"] == 1

    assert math.isfinite(
        result["perplexity"]
    )

    print("测试10：未知词困惑度，通过")

    print("\n全部10项语言模型单元测试通过！")


if __name__ == "__main__":

    main()
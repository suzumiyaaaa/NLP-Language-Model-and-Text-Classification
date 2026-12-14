import math

from naive_bayes import MultinomialNaiveBayes
from classification_metrics import evaluate_classification


def main():

    print("=" * 60)
    print("朴素贝叶斯分类器单元测试")
    print("=" * 60)

    documents = [

        ["酒店", "很好"],

        ["服务", "很好"],

        ["酒店", "很差"],

        ["服务", "很差"]

    ]

    labels = [1, 1, 0, 0]

    model = MultinomialNaiveBayes(
        alpha=1.0
    ).fit(documents, labels)

    # 测试1：类别统计

    assert model.class_counts[0] == 2
    assert model.class_counts[1] == 2

    print("测试1：类别统计，通过")

    # 测试2：词表构建

    assert len(model.vocabulary) == 4

    print("测试2：词表构建，通过")

    # 测试3：类别词频

    assert model.word_counts[1]["很好"] == 2

    assert model.word_counts[0]["很差"] == 2

    assert model.word_counts[1]["很差"] == 0

    print("测试3：类别词频统计，通过")

    # 测试4：先验概率

    assert math.isclose(

        model.prior_probability(1),

        0.5

    )

    assert math.isclose(

        model.prior_probability(0),

        0.5

    )

    print("测试4：先验概率计算，通过")

    # 测试5：条件概率
    #
    # 正向类别总词次 = 4
    # 全局词表大小 = 4
    # P(很好|正向) = (2+1)/(4+4)

    expected = 3 / 8

    actual = model.word_probability(
        "很好",
        1
    )

    assert math.isclose(actual, expected)

    print("测试5：条件概率计算，通过")

    # 测试6：平滑验证
    #
    # P(很差|正向) = (0+1)/(4+4)

    assert math.isclose(

        model.word_probability("很差", 1),

        1 / 8

    )

    print("测试6：拉普拉斯平滑，通过")

    # 测试7：概率归一化

    for label in [0, 1]:

        total = sum(

            model.word_probability(word, label)

            for word in model.vocabulary

        )

        assert math.isclose(total, 1.0)

    print("测试7：条件概率归一化，通过")

    # 测试8：正向分类

    assert model.predict_one(
        ["酒店", "很好"]
    ) == 1

    print("测试8：正向分类，通过")

    # 测试9：负向分类

    assert model.predict_one(
        ["酒店", "很差"]
    ) == 0

    print("测试9：负向分类，通过")

    # 测试10：未知词处理

    scores1 = model.joint_log_scores(
        ["很好"]
    )

    scores2 = model.joint_log_scores(
        ["很好", "未知词"]
    )

    assert scores1 == scores2

    print("测试10：未知词处理，通过")

    # 测试11：后验概率

    probabilities = model.predict_proba_one(
        ["很好"]
    )

    assert math.isclose(

        sum(probabilities.values()),

        1.0

    )

    assert math.isclose(

        probabilities[1],

        0.75

    )

    print("测试11：后验概率计算，通过")

    # 测试12：分类评价指标

    result = evaluate_classification(

        [1, 1, 0, 0],

        [1, 0, 1, 0]

    )

    assert result["tp"] == 1
    assert result["tn"] == 1
    assert result["fp"] == 1
    assert result["fn"] == 1

    assert result["accuracy"] == 0.5
    assert result["precision"] == 0.5
    assert result["recall"] == 0.5
    assert result["f1"] == 0.5

    print("测试12：分类评价指标，通过")

    # 测试13：重复词语的影响

    scores = model.joint_log_scores(
        ["很好", "很好"]
    )

    expected_score = (

        math.log(0.5)

        + 2 * math.log(3 / 8)

    )

    assert math.isclose(

        scores[1],

        expected_score

    )

    print("测试13：多项式词频特征，通过")

    # 测试14：全部为未知词时回退到先验概率

    probabilities = model.predict_proba_one(
        ["未知词"]
    )

    assert math.isclose(probabilities[0], 0.5)

    assert math.isclose(probabilities[1], 0.5)

    print("测试14：全未知词处理，通过")

    print("\n全部14项朴素贝叶斯单元测试通过！")


if __name__ == "__main__":

    main()
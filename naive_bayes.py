import math

from collections import Counter


class MultinomialNaiveBayes:

    def __init__(self, alpha=1.0):

        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha 必须为有限正数")

        self.alpha = float(alpha)

        self.classes = []

        self.vocabulary = set()

        self.class_counts = Counter()

        self.word_counts = {}

        self.class_token_counts = Counter()

        self.class_log_prior = {}

        self.feature_log_prob = {}

        self.default_log_prob = {}

        self.fitted = False

    # ======================================
    # 1. 模型训练
    # ======================================

    def fit(self, documents, labels):

        self.fitted = False

        documents = list(documents)
        labels = list(labels)

        if len(documents) != len(labels):
            raise ValueError("文本与标签数量不一致")

        if not documents:
            raise ValueError("训练集为空")

        self.classes = sorted(set(labels))

        if set(self.classes) != {0, 1}:
            raise ValueError("训练集必须包含0和1两个类别")

        self.class_counts = Counter(labels)

        self.vocabulary = set()

        self.word_counts = {
            label: Counter()
            for label in self.classes
        }

        self.class_token_counts = Counter()

        self.class_log_prior = {}

        self.feature_log_prob = {}

        self.default_log_prob = {}

        # ----------------------------------
        # 统计每个类别的词频
        # ----------------------------------

        for tokens, label in zip(documents, labels):

            self.vocabulary.update(tokens)

            self.word_counts[label].update(tokens)

            self.class_token_counts[label] += len(tokens)

        if not self.vocabulary:
            raise ValueError("训练词表为空")

        vocabulary_size = len(self.vocabulary)

        total_documents = len(documents)

        # ----------------------------------
        # 计算类别先验概率及条件概率
        # ----------------------------------

        for label in self.classes:

            self.class_log_prior[label] = math.log(
                self.class_counts[label] / total_documents
            )

            denominator = (
                self.class_token_counts[label]
                + self.alpha * vocabulary_size
            )

            # 某词存在于全局训练词表，
            # 但没有在当前类别中出现时的概率
            self.default_log_prob[label] = math.log(
                self.alpha / denominator
            )

            self.feature_log_prob[label] = {

                word: math.log(
                    (count + self.alpha) / denominator
                )

                for word, count
                in self.word_counts[label].items()

            }

        # ----------------------------------
        # 训练数据一致性检查
        # ----------------------------------

        assert sum(
            self.class_counts.values()
        ) == total_documents

        for label in self.classes:

            assert sum(
                self.word_counts[label].values()
            ) == self.class_token_counts[label]

        assert math.isclose(

            sum(
                math.exp(value)
                for value in self.class_log_prior.values()
            ),

            1.0,

            rel_tol=1e-10

        )

        self.fitted = True

        return self

    # ======================================
    # 2. 检查训练状态
    # ======================================

    def check_fitted(self):

        if not self.fitted:
            raise RuntimeError("模型尚未训练")

    # ======================================
    # 3. 类别先验概率
    # ======================================

    def prior_probability(self, label):

        self.check_fitted()

        return math.exp(
            self.class_log_prior[label]
        )

    # ======================================
    # 4. 词语条件概率
    # ======================================

    def word_probability(self, word, label):

        self.check_fitted()

        if word not in self.vocabulary:
            raise ValueError("该词不在训练词表中")

        value = self.feature_log_prob[label].get(

            word,

            self.default_log_prob[label]

        )

        return math.exp(value)

    # ======================================
    # 5. 计算分类分数
    # ======================================

    def joint_log_scores(self, tokens):

        self.check_fitted()

        # 仅使用训练词表中的词语
        counts = Counter(

            token

            for token in tokens

            if token in self.vocabulary

        )

        scores = {}

        for label in self.classes:

            score = self.class_log_prior[label]

            for word, count in counts.items():

                log_probability = (
                    self.feature_log_prob[label].get(

                        word,

                        self.default_log_prob[label]

                    )
                )

                score += count * log_probability

            scores[label] = score

        return scores

    # ======================================
    # 6. 预测单条评论
    # ======================================

    def predict_one(self, tokens):

        scores = self.joint_log_scores(tokens)

        return max(

            self.classes,

            key=lambda label: scores[label]

        )

    # ======================================
    # 7. 批量预测
    # ======================================

    def predict(self, documents):

        return [

            self.predict_one(tokens)

            for tokens in documents

        ]

    # ======================================
    # 8. 计算归一化后验概率
    # ======================================

    def predict_proba_one(self, tokens):

        scores = self.joint_log_scores(tokens)

        # 减去最大分数，避免指数运算下溢
        max_score = max(scores.values())

        probabilities = {

            label: math.exp(score - max_score)

            for label, score in scores.items()

        }

        denominator = sum(probabilities.values())

        return {

            label: value / denominator

            for label, value in probabilities.items()

        }

    # ======================================
    # 9. 获取模型统计信息
    # ======================================

    def statistics(self):

        self.check_fitted()

        return {

            "model": "Multinomial Naive Bayes",

            "alpha": self.alpha,

            "vocabulary_size": len(self.vocabulary),

            "class_counts": dict(self.class_counts),

            "class_token_counts": dict(
                self.class_token_counts
            ),

            "class_prior": {

                label: self.prior_probability(label)

                for label in self.classes

            }

        }
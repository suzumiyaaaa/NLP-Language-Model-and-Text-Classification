import math

from collections import Counter


BOS = "<BOS>"
EOS = "<EOS>"
UNK = "<UNK>"

SPECIAL_TOKENS = {BOS, EOS, UNK}


# ==========================================
# 1. 构建词表
# ==========================================

def build_vocabulary(documents, min_freq=1):

    if min_freq < 1:
        raise ValueError("min_freq 必须大于等于1")

    counter = Counter()

    for document in documents:
        counter.update(document)

    vocabulary = {
        word
        for word, count in counter.items()
        if count >= min_freq
    }

    # 避免原始词语与特殊标记冲突
    if vocabulary & SPECIAL_TOKENS:
        raise ValueError("原始词表包含保留标记")

    return vocabulary


# ==========================================
# 2. 基础语言模型
# ==========================================

class BaseLanguageModel:

    def __init__(self, vocabulary, k=0.1):

        if k <= 0:
            raise ValueError("平滑参数 k 必须大于0")

        self.k = float(k)

        self.vocabulary = (
            set(vocabulary) - SPECIAL_TOKENS
        )

        # BOS 不属于预测词表
        self.output_vocabulary = (
            self.vocabulary | {EOS, UNK}
        )

        self.vocab_size = len(
            self.output_vocabulary
        )

        self.fitted = False

    def encode(self, tokens):

        return [
            token
            if token in self.vocabulary
            else UNK

            for token in tokens
        ]

    def check_fitted(self):

        if not self.fitted:
            raise RuntimeError("模型尚未训练")


# ==========================================
# 3. Unigram 语言模型
# ==========================================

class UnigramModel(BaseLanguageModel):

    def __init__(self, vocabulary, k=0.1):

        super().__init__(vocabulary, k)

        self.word_counts = Counter()

        self.total_tokens = 0

        self.documents = 0

    def fit(self, documents):

        self.word_counts.clear()

        self.total_tokens = 0
        self.documents = 0

        for tokens in documents:

            sequence = (
                self.encode(tokens) + [EOS]
            )

            self.word_counts.update(sequence)

            self.total_tokens += len(sequence)

            self.documents += 1

        if self.documents == 0:
            raise ValueError("训练数据为空")

        assert (
            sum(self.word_counts.values())
            == self.total_tokens
        )

        self.fitted = True

        return self

    def probability(self, word):

        self.check_fitted()

        if word == BOS:
            raise ValueError(
                "BOS 不是预测目标"
            )

        if word not in self.output_vocabulary:
            word = UNK

        numerator = (
            self.word_counts[word] + self.k
        )

        denominator = (

            self.total_tokens

            + self.k * self.vocab_size

        )

        return numerator / denominator

    def log_likelihood(self, tokens):

        sequence = self.encode(tokens) + [EOS]

        log_probability = sum(

            math.log(self.probability(word))

            for word in sequence

        )

        return log_probability, len(sequence)

    def statistics(self):

        return {

            "model": "Unigram",

            "documents": self.documents,

            "vocabulary_size": self.vocab_size,

            "total_tokens": self.total_tokens,

            "observed_unigrams": len(
                self.word_counts
            ),

            "unknown_count": self.word_counts[UNK],

            "k": self.k

        }


# ==========================================
# 4. Bigram 语言模型
# ==========================================

class BigramModel(BaseLanguageModel):

    def __init__(self, vocabulary, k=0.1):

        super().__init__(vocabulary, k)

        self.bigram_counts = Counter()

        self.context_counts = Counter()

        self.total_bigrams = 0

        self.documents = 0

    def fit(self, documents):

        self.bigram_counts.clear()

        self.context_counts.clear()

        self.total_bigrams = 0

        self.documents = 0

        for tokens in documents:

            sequence = (

                [BOS]

                + self.encode(tokens)

                + [EOS]

            )

            for previous, current in zip(
                sequence,
                sequence[1:]
            ):

                self.bigram_counts[
                    (previous, current)
                ] += 1

                self.context_counts[
                    previous
                ] += 1

                self.total_bigrams += 1

            self.documents += 1

        if self.documents == 0:
            raise ValueError("训练数据为空")

        # 计数一致性检查
        assert (
            sum(self.bigram_counts.values())
            == self.total_bigrams
        )

        assert (
            sum(self.context_counts.values())
            == self.total_bigrams
        )

        assert (
            self.context_counts[BOS]
            == self.documents
        )

        self.fitted = True

        return self

    def probability(self, previous, current):

        self.check_fitted()

        if previous == EOS:

            raise ValueError(
                "EOS 不作为后续词语的上下文"
            )

        if current == BOS:

            raise ValueError(
                "BOS 不是预测目标"
            )

        if (
            previous != BOS
            and previous not in self.output_vocabulary
        ):

            previous = UNK

        if current not in self.output_vocabulary:

            current = UNK

        numerator = (

            self.bigram_counts[
                (previous, current)
            ]

            + self.k

        )

        denominator = (

            self.context_counts[previous]

            + self.k * self.vocab_size

        )

        return numerator / denominator

    def log_likelihood(self, tokens):

        sequence = (

            [BOS]

            + self.encode(tokens)

            + [EOS]

        )

        log_probability = 0.0

        for previous, current in zip(
            sequence,
            sequence[1:]
        ):

            probability = self.probability(
                previous,
                current
            )

            log_probability += math.log(
                probability
            )

        return (
            log_probability,
            len(sequence) - 1
        )

    def statistics(self):

        return {

            "model": "Bigram",

            "documents": self.documents,

            "vocabulary_size": self.vocab_size,

            "total_bigrams": self.total_bigrams,

            "unique_bigrams": len(
                self.bigram_counts
            ),

            "unique_contexts": len(
                self.context_counts
            ),

            "k": self.k

        }


# ==========================================
# 5. 困惑度计算
# ==========================================

def evaluate_perplexity(model, documents):

    total_log_probability = 0.0

    total_predictions = 0

    total_words = 0

    unknown_words = 0

    document_count = 0

    for tokens in documents:

        log_probability, count = (
            model.log_likelihood(tokens)
        )

        total_log_probability += log_probability

        total_predictions += count

        total_words += len(tokens)

        unknown_words += sum(

            token not in model.vocabulary

            for token in tokens

        )

        document_count += 1

    if total_predictions == 0:
        raise ValueError("评价数据为空")

    average_negative_log_likelihood = (

        -total_log_probability
        / total_predictions

    )

    perplexity = math.exp(
        average_negative_log_likelihood
    )

    return {

        "documents": document_count,

        "total_words": total_words,

        "predicted_tokens": total_predictions,

        "unknown_words": unknown_words,

        "unknown_rate": (

            unknown_words / total_words

            if total_words else 0

        ),

        "log_likelihood": total_log_probability,

        "cross_entropy_nats": (
            average_negative_log_likelihood
        ),

        "cross_entropy_bits": (

            average_negative_log_likelihood

            / math.log(2)

        ),

        "perplexity": perplexity

    }
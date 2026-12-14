def safe_divide(numerator, denominator):

    return (
        numerator / denominator
        if denominator > 0
        else 0.0
    )


def evaluate_classification(y_true, y_pred):

    y_true = list(y_true)

    y_pred = list(y_pred)

    if len(y_true) != len(y_pred):

        raise ValueError("标签与预测数量不一致")

    if not y_true:

        raise ValueError("测试集为空")

    if not set(y_true).issubset({0, 1}):

        raise ValueError("真实标签必须为0或1")

    if not set(y_pred).issubset({0, 1}):

        raise ValueError("预测标签必须为0或1")

    tp = 0
    tn = 0
    fp = 0
    fn = 0

    for truth, prediction in zip(y_true, y_pred):

        if truth == 1 and prediction == 1:

            tp += 1

        elif truth == 0 and prediction == 0:

            tn += 1

        elif truth == 0 and prediction == 1:

            fp += 1

        elif truth == 1 and prediction == 0:

            fn += 1

    precision = safe_divide(tp, tp + fp)

    recall = safe_divide(tp, tp + fn)

    f1 = safe_divide(

        2 * precision * recall,

        precision + recall

    )

    accuracy = safe_divide(

        tp + tn,

        len(y_true)

    )

    specificity = safe_divide(

        tn,

        tn + fp

    )

    assert tp + tn + fp + fn == len(y_true)

    return {

        "samples": len(y_true),

        "positive_samples": tp + fn,

        "negative_samples": tn + fp,

        "predicted_positive": tp + fp,

        "predicted_negative": tn + fn,

        "tp": tp,

        "tn": tn,

        "fp": fp,

        "fn": fn,

        "accuracy": accuracy,

        "precision": precision,

        "recall": recall,

        "f1": f1,

        "specificity": specificity,

        "confusion_matrix": [

            [tn, fp],

            [fn, tp]

        ]

    }
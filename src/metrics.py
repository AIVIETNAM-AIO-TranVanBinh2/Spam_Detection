import math
def conf_matrix(y_true, y_pred):
    """
    Compute TP, TN, FP, FN from ground-truth and predicted labels.
    Assuming: spam = 1 (Positive), ham = 0 (Negative).
    """
    tp = 0
    tn = 0
    fp = 0
    fn = 0

    for actual, predicted in zip(y_true, y_pred):
        if actual == 1 and predicted == 1:    # Spam detected
            tp += 1
        elif actual == 0 and predicted == 0:  # Legitimate message allowed
            tn += 1
        elif actual == 0 and predicted == 1:  # Legitimate message blocked by model
            fp += 1
        elif actual == 1 and predicted == 0:  # Spam missed
            fn += 1

    cm = [[tn, fp], [fn, tp]]
    return cm


def spam_metrics(cm):
    """
    Input: Four values from Confusion Matrix (tp, tn, fp, fn).
    Output: Dictionary of SC%, BH%, Acc%, and MCC.
    """
    tp = cm[1][1]
    tn = cm[0][0]
    fp = cm[0][1]
    fn = cm[1][0]

    total_actual_spam = tp + fn
    total_actual_ham = tn + fp
    total_predict_spam = tp + fp
    total_messages = tp + tn + fp + fn

    # Spam Caught - Recall  (%): Total true spam / total spam in dataset
    # Higher is better
    spam_caught = round((tp / total_actual_spam) * 100, 2) if total_actual_spam > 0 else 0.0

    # Blocked Hams (%): Total false spam / total ham in dataset
    # Lower is better
    blocked_hams = round((fp / total_actual_ham) * 100, 2) if total_actual_ham > 0 else 0.0

    # Accuracy (%): Total true labeled spam and ham / total message in dataset
    # (Higher -> Better)
    accuracy = round(((tp + tn) / total_messages) * 100, 2) if total_messages > 0 else 0.0

    # MCC (-1 to 1): Approaching 1 is better
    numerator = (tp * tn) - (fp * fn)
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = round(numerator / denominator, 3) if denominator != 0 else 0.0

    #F1 score: Approaching 1 is better
    precision = tp/total_predict_spam if total_predict_spam != 0 else 0.0
    recall = spam_caught/100
    f1_score = round(2 * (precision * recall) / (precision + recall), 3) if (precision + recall) != 0 else 0.0


    return {
        "SC%": spam_caught,
        "BH%": blocked_hams,
        "Acc%": accuracy,
        "MCC": mcc,
        "F1": f1_score
    }

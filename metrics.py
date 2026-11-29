import math
import numpy as np


def confusion_matrix(y_true, y_pred):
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

    return tp, tn, fp, fn


def spam_metrics(tp, tn, fp, fn):
    """
    Input: Four values from Confusion Matrix (tp, tn, fp, fn).
    Output: Dictionary of SC%, BH%, Acc%, and MCC.
    """
    total_actual_spam = tp + fn
    total_actual_ham = tn + fp
    total_messages = tp + tn + fp + fn

    # Spam Caught (%): Total true spam / total spam in dataset
    # Higher is better
    spam_caught = (tp / total_actual_spam) * 100 if total_actual_spam > 0 else 0.0

    # Blocked Hams (%): Total false spam / total ham in dataset
    # Lower is better
    blocked_hams = (fp / total_actual_ham) * 100 if total_actual_ham > 0 else 0.0

    # Accuracy (%): Total true labeled spam and ham / total message in dataset
    # (Higher -> Better)
    accuracy = ((tp + tn) / total_messages) * 100 if total_messages > 0 else 0.0

    # MCC (-1 to 1): Approaching 1 is better
    numerator = (tp * tn) - (fp * fn)
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = numerator / denominator if denominator != 0 else 0.0

    return {
        "SC%": round(spam_caught, 2),
        "BH%": round(blocked_hams, 2),
        "Acc%": round(accuracy, 2),
        "MCC": round(mcc, 3),
    }


# Run only in this file
if __name__ == "__main__":
    y_true = np.array([1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1])
    y_pred = np.array([1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 0])

    print("True:     ", y_true)
    print("Predicted:", y_pred)

    tp, tn, fp, fn = confusion_matrix(y_true, y_pred)
    print(f"\nTP (true spam):  {tp}")
    print(f"TN (true ham):   {tn}")
    print(f"FP (false spam): {fp}")
    print(f"FN (false ham):  {fn}")

    metrics = spam_metrics(tp, tn, fp, fn)
    print("\n--- Evaluation Metrics ---")
    print(f"Spam Caught:  {metrics['SC%']}%")
    print(f"Blocked Hams: {metrics['BH%']}%")
    print(f"Accuracy:     {metrics['Acc%']}%")
    print(f"MCC:          {metrics['MCC']}")

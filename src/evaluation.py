import numpy as np
from sklearn.metrics import confusion_matrix, precision_score, recall_score


# Returns binary predictions where the top X% highest-risk customers are flagged
def predict_top_k(y_proba, intervention_rate):
    cutoff = np.percentile(y_proba, 100 * (1 - intervention_rate))
    return (y_proba >= cutoff).astype(int)

# Returns computed precision and recall under a fixed threshold
def precision_recall_at_threshold(y_test, y_proba, threshold):
    y_pred = (y_proba >= threshold).astype(int)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred)
    return precision, recall

# Returns computed precision and recall under a fixed intervention rate
def precision_recall_at_rate(y_test, y_proba, rate):
    k = int(rate * len(y_proba))
    top_idx = np.argsort(y_proba)[-k:]  # indices of top k probabilities
    
    y_pred = np.zeros_like(y_test, dtype=int)
    y_pred[top_idx] = 1

    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred)

    return precision, recall
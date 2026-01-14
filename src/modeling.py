from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

def build_logistic_pipeline(preprocessor):
    return Pipeline([
        ("prep", preprocessor),
        ("model", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
        ))
    ])


def build_dt_pipeline(preprocessor):
    return Pipeline([
        ("prep", preprocessor),
        ("model", DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=50,
            class_weight="balanced",
            random_state=42
        ))
    ])

def build_rf_pipeline(preprocessor):
    return Pipeline([
        ("prep", preprocessor),
        ("model", RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            random_state=42,
            class_weight="balanced"
        ))
    ])
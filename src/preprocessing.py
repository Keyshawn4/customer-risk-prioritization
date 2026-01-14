from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

def build_preprocessor(num_features, bin_features, cat_features):
    # Create sub-pipelines to handle imputation
    num_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    bin_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent"))
    ])

    cat_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Create preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_transformer, num_features),
            ("bin", bin_transformer, bin_features),
            ("cat", cat_transformer, cat_features)
        ]
    )
    return preprocessor
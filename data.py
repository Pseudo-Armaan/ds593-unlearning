import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_adult(test_size=0.2, seed=0):
    # Download UCI Adult (cached after the first run)
    df = fetch_openml("adult", version=2, as_frame=True).frame

    # Clean
    df = df.dropna()                                  # drop rows with missing values
    df = df.drop(columns=["fnlwgt", "education"])     # fnlwgt is a sampling weight; education duplicates education-num

    # Target: 1 if income > 50K, else 0
    y = (df["class"] == ">50K").astype(int).to_numpy()
    X = df.drop(columns=["class"])

    cat_cols = X.select_dtypes(include=["category", "object"]).columns.tolist()
    num_cols = X.select_dtypes(include="number").columns.tolist()

    # 80/20 split, keeping the same class balance in both
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )

    # Scale numeric columns, one-hot encode categorical ones (fit on train only)
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])
    X_train = pre.fit_transform(X_train)
    X_test = pre.transform(X_test)

    # Each training record gets an ID so it can be deleted later
    record_ids = np.arange(len(y_train))

    return X_train, X_test, y_train, y_test, record_ids


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, ids = load_adult()
    print("Train:", X_train.shape, "Test:", X_test.shape)
    print("Share of >50K in train:", round(y_train.mean(), 3))
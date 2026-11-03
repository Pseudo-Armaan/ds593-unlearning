import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from data import load_adult


class FullRetrain:
    """One model trained on all data. Each deletion retrains it from scratch."""

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, X, y, ids):
        self.X, self.y, self.ids = X, y, ids
        self._train()
        return self

    def _train(self):
        self.model = LogisticRegression(max_iter=1000, random_state=self.seed)
        self.model.fit(self.X, self.y)

    def predict(self, X):
        return self.model.predict(X)

    def delete(self, del_ids):
        # Remove the records, then retrain from scratch. Returns retrain time in seconds.
        keep = ~np.isin(self.ids, del_ids)
        self.X, self.y, self.ids = self.X[keep], self.y[keep], self.ids[keep]
        start = time.perf_counter()
        self._train()
        return time.perf_counter() - start


def evaluate(model, X_test, y_test):
    preds = model.predict(X_test)
    return {
        "accuracy": round(accuracy_score(y_test, preds), 4),
        "f1": round(f1_score(y_test, preds), 4),
        "minority_recall": round(recall_score(y_test, preds), 4),  # recall on >50K class
    }


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, ids = load_adult()

    model = FullRetrain().fit(X_train, y_train, ids)
    print("Before deletion:", evaluate(model, X_test, y_test))

    # Simulate 10 deletion requests, one at a time
    rng = np.random.default_rng(0)
    to_delete = rng.choice(ids, size=10, replace=False)
    times = [model.delete([rid]) for rid in to_delete]

    print("Average retrain time per deletion:", round(np.mean(times), 4), "s")
    print("After deletion:", evaluate(model, X_test, y_test))
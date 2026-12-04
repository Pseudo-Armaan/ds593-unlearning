import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from data import load_adult
from baseline import evaluate


class SISA:
    """Data split into disjoint shards, one model per shard.
    A deletion retrains only the shards that held the deleted records."""

    def __init__(self, n_shards=5, strategy="random", aggregation="vote", seed=0):
        if strategy not in ("random", "stratified", "feature"):
            raise ValueError("strategy must be 'random', 'stratified' or 'feature'")
        if aggregation not in ("vote", "average"):
            raise ValueError("aggregation must be 'vote' or 'average'")
        
        self.n_shards = n_shards
        self.strategy = strategy 
        self.aggregation = aggregation 
        self.seed = seed

    def _assign_shards(self, y, shard_by=None):
        """Returns an array giving the shard number of each record."""
        rng = np.random.default_rng(self.seed)
        n = len(y)
        assign = np.empty(n, dtype=int)
        if self.strategy == "feature":
            # Split a numeric feature (age in our case) into n_shards equal-size ranges:
            # shard 0 is lowest values, shard n_shards-1 is highest values.
            cuts = np.linspace(0, 1, self.n_shards + 1)[1:-1]
            self.bin_edges = np.quantile(shard_by, cuts) # feature values at those points
            assign = np.searchsorted(self.bin_edges, shard_by, side="right")
            sizes = np.bincount(assign, minlength=self.n_shards)
            if (sizes == 0).any():
                raise ValueError(f"Some shards are empty (sizes {sizes.tolist()}); ") #feature has too few distinct values for the current num of shards
        elif self.strategy == "random":
            assign[rng.permutation(n)] = np.arange(n) % self.n_shards
        else:
            for c in np.unique(y):
                idx = rng.permutation(np.flatnonzero(y == c))
                assign[idx] = np.arange(len(idx)) % self.n_shards
        return assign

    def fit(self, X, y, ids, shard_by=None): 
        if self.strategy == "feature":
            if shard_by is None or len(shard_by) != len(y):
                raise ValueError("strategy='feature' needs shard_by")
            shard_by = np.asarray(shard_by)
        assign = self._assign_shards(y, shard_by)
        self.shards = []
        for s in range(self.n_shards):
            mask = assign == s
            self.shards.append({"X": X[mask], "y": y[mask], "ids": ids[mask]})

        #lookup by record ID -> shard number 
        self.shard_of = dict(zip(ids.tolist(), assign.tolist()))

        self.models = [None] * self.n_shards
        for s in range(self.n_shards):
            self._train_shard(s)
        return self
        return self

    def _train_shard(self, s):
        X, y = self.shards[s]["X"], self.shards[s]["y"]
        if len(np.unique(y)) < 2:
            raise ValueError(f"Shard {s} has only one class; cannot train logistic regression.")
        model = LogisticRegression(max_iter=1000, random_state=self.seed)
        model.fit(X, y)
        self.models[s] = model


    def predict_proba(self, X):
        #average the shard models' predicted probabilities
        return np.mean([m.predict_proba(X) for m in self.models], axis=0)

    def predict(self, X):
        if self.aggregation == "average":
            return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

        #majority vote
        votes = np.array([m.predict(X) for m in self.models])
        share = votes.mean(axis=0)
        preds = (share > 0.5).astype(int)
        #fall back to averaged probability if tied
        ties = share == 0.5
        if ties.any():
            preds[ties] = (self.predict_proba(X[ties])[:, 1] >= 0.5).astype(int)
        return preds

    def delete(self, del_ids):
        del_ids = [rid for rid in np.atleast_1d(del_ids).tolist() if rid in self.shard_of]

        affected = {}
        for rid in del_ids:
            affected.setdefault(self.shard_of.pop(rid), []).append(rid)

        for s, rids in affected.items():
            sh = self.shards[s]
            keep = ~np.isin(sh["ids"], rids)
            sh["X"], sh["y"], sh["ids"] = sh["X"][keep], sh["y"][keep], sh["ids"][keep]

        #retrain only the affected shards
        start = time.perf_counter()
        for s in affected:
            self._train_shard(s)
        return time.perf_counter() - start


if __name__ == "__main__":
    from data import load_adult
    from baseline import evaluate

    X_train, X_test, y_train, y_test, ids = load_adult()
    model = SISA(n_shards=5).fit(X_train, y_train, ids)
    print("Before deletion:", evaluate(model, X_test, y_test))

    #scaling keeps the order of ages)
    age_model = SISA(n_shards=5, strategy="feature").fit(X_train, y_train, ids, shard_by=X_train[:, 0])
    print("Age-sharded:", evaluate(age_model, X_test, y_test))
    for s, sh in enumerate(age_model.shards):
        print(f"  shard {s}: {len(sh['ids'])} records, share >50K = {sh['y'].mean():.3f}")

    rng = np.random.default_rng(0)  # same seed as baseline
    to_delete = rng.choice(ids, size=10, replace=False)
    times = [model.delete([rid]) for rid in to_delete]
    print("Average retrain time per deletion:", round(np.mean(times), 4), "s")
    print("After deletion:", evaluate(model, X_test, y_test))
import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from data import load_adult
from baseline import evaluate

def balanced_groups(group_ids, n_bins, rng):
    """Assign groups to represent users with multiple records to n_bins bins. Every record of a group will be
    in the same bin. Returns the bin number of each record."""
    groups, inverse, counts = np.unique(group_ids, return_inverse=True, return_counts=True)
    if len(groups) < n_bins:
        raise ValueError(f"Only {len(groups)} users for {n_bins} bins; every bin needs at least one user.")
    order = rng.permutation(len(groups))
    order = order[np.argsort(-counts[order], kind="stable")]
    load = np.zeros(n_bins, dtype=int)
    bin_of_group = np.empty(len(groups), dtype=int)
    for g in order:
        b = int(np.argmin(load))
        bin_of_group[g] = b
        load[b] += counts[g]
    return bin_of_group[inverse]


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

    def fit(self, X, y, ids, shard_by=None, user_ids=None, sources=None): 
        """
        user_ids: optionally, user each record belongs to
        When given, all of a user's records go into the same shard, so deleting a user still retrains only one shard

        sources: optionally in combination with user_ids, where each record came from
        Allows a user to delete their data from one source only
        """
        if self.strategy == "feature":
            if shard_by is None or len(shard_by) != len(y):
                raise ValueError("strategy='feature' needs shard_by")
            shard_by = np.asarray(shard_by)
        if sources is not None and user_ids is None:
            raise ValueError("sources needs user_ids")
        if user_ids is not None:
            user_ids = np.asarray(user_ids)
            if len(user_ids) != len(y):
                raise ValueError("user_ids needs one value per record")
            if self.strategy != "random":
                raise ValueError("user_ids is only supported with strategy='random'")
            assign = balanced_groups(user_ids, self.n_shards, np.random.default_rng(self.seed))
        else:
            assign = self._assign_shards(y, shard_by)
        self._index_users(ids, user_ids, sources)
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
    
    def _index_users(self, ids, user_ids, sources):
        """lookups for user-level deletion: record -> user, user -> records, record -> source."""
        self.user_of, self.records_of, self.source_of = None, None, None
        if user_ids is None:
            return
        self.user_of = dict(zip(ids.tolist(), user_ids.tolist()))
        self.records_of = {}
        for rid, user in self.user_of.items():
            self.records_of.setdefault(user, []).append(rid)
        if sources is not None:
            sources = np.asarray(sources)
            if len(sources) != len(ids):
                raise ValueError("sources needs one value per record")
            self.source_of = dict(zip(ids.tolist(), sources.tolist()))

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

    def delete_user(self, user, source=None):
        """forget all of a user's records, or only those from one source (requires fit(..., user_ids=...))
        returns retrain time in seconds."""
        return self.delete_users([user], source=source)  
    
    def delete_users(self, users, source=None):
        """a batch of deletion requests 
        returns retrain time."""
        if self.records_of is None:
            raise ValueError("delete_users needs fit(..., user_ids=...)")
        if source is not None and self.source_of is None:
            raise ValueError("deleting by source needs fit(..., sources=...)")
        to_delete = []
        for user in users:
            current = [rid for rid in self.records_of.get(user, []) if rid in self.shard_of]
            chosen = current if source is None else [r for r in current if self.source_of[r] == source]
            gone = set(chosen)
            remaining = [rid for rid in current if rid not in gone]
            if remaining:
                self.records_of[user] = remaining
            else:
                self.records_of.pop(user, None)
            to_delete += chosen
        if not to_delete:
            return 0.0
        return self.delete(to_delete)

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
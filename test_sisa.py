#Sanity checks for SISA using synthetic data (run with python test_sisa.py)
import numpy as np
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score
from sisa import SISA
from baseline import FullRetrain


def make_data(n=5000, seed=0):
    X, y = make_classification(n_samples=n, n_features=40, weights=[0.75], random_state=seed)
    return X, y, np.arange(n)


def make_split(n_train=5000, n_test=2000):
    X, y, _ = make_data(n_train + n_test)
    return X[:n_train], y[:n_train], np.arange(n_train), X[n_train:], y[n_train:]


def test_shards_are_disjoint_and_complete():
    X, y, ids = make_data()
    m = SISA(n_shards=5).fit(X, y, ids)
    all_ids = np.concatenate([sh["ids"] for sh in m.shards])
    assert len(all_ids) == len(ids) and set(all_ids) == set(ids)


def test_stratified_keeps_class_balance():
    X, y, ids = make_data()
    m = SISA(n_shards=5, strategy="stratified").fit(X, y, ids)
    for sh in m.shards:
        assert abs(sh["y"].mean() - y.mean()) < 0.01


def test_deleted_id_is_gone():
    X, y, ids = make_data()
    m = SISA(n_shards=5).fit(X, y, ids)
    m.delete([42, 7])
    for sh in m.shards:
        assert 42 not in sh["ids"] and 7 not in sh["ids"]
    assert 42 not in m.shard_of


def test_only_affected_shard_retrains():
    X, y, ids = make_data()
    m = SISA(n_shards=5).fit(X, y, ids)
    target = m.shard_of[42]
    before = [model.coef_.copy() for model in m.models]
    m.delete([42])
    for s, model in enumerate(m.models):
        same = np.array_equal(before[s], model.coef_)
        assert same == (s != target), f"shard {s}: unchanged={same}"


def test_one_shard_matches_full_retrain():
    X, y, ids, Xte, yte = make_split()
    sisa = SISA(n_shards=1).fit(X, y, ids)
    full = FullRetrain().fit(X, y, ids)
    assert np.array_equal(sisa.predict(Xte), full.predict(Xte))


def test_aggregations_are_reasonable():
    X, y, ids, Xte, yte = make_split()
    for agg in ("vote", "average"):
        m = SISA(n_shards=4, aggregation=agg).fit(X, y, ids)
        assert accuracy_score(yte, m.predict(Xte)) > 0.75


def test_deleting_twice_is_harmless():
    X, y, ids = make_data()
    m = SISA(n_shards=5).fit(X, y, ids)
    m.delete([42])
    m.delete([42])  #already deleted
    assert sum(len(sh["ids"]) for sh in m.shards) == len(ids) - 1


def test_feature_sharding_splits_by_value():
    X, y, ids = make_data()
    m = SISA(n_shards=5, strategy="feature").fit(X, y, ids, shard_by=X[:, 0])
    sizes = [len(sh["ids"]) for sh in m.shards]
    assert max(sizes) - min(sizes) <= 2 #equal-size ranges
    for s in range(4): # shard s holds lower values than shard s+1
        assert m.shards[s]["X"][:, 0].max() <= m.shards[s + 1]["X"][:, 0].min()


def test_feature_sharding_with_repeated_values():
    # one age must never be split across shards (lowk defeats the purpose)
    rng = np.random.default_rng(0)
    age = rng.integers(17, 91, size=5000).astype(float)
    X, y, ids = make_data()
    m = SISA(n_shards=5, strategy="feature").fit(X, y, ids, shard_by=age)
    shard_ages = [set(age[sh["ids"]]) for sh in m.shards]
    for a in range(5):
        for b in range(a + 1, 5):
            assert not (shard_ages[a] & shard_ages[b])


def test_feature_sharding_needs_shard_by():
    X, y, ids = make_data()
    try:
        SISA(strategy="feature").fit(X, y, ids)
        assert False, "should have raised"
    except ValueError:
        pass


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)

#Sanity checks for user-level deletion (run with python test_users.py)
#Uses synthetic data where each simulated user owns several records from different sources.
import numpy as np
from sklearn.linear_model import LogisticRegression
from sisa import SISA
from sliced_sisa import SlicedSISA
from test_sisa import make_data

from users import SOURCES, assign_sources, lookalike_users, random_users


def make_users(n_records, seed=0):
    """random users with one record per source they use (so 1-3 records)"""
    user_ids = random_users(n_records, seed)
    return user_ids, assign_sources(user_ids, seed)

def test_simulated_users_have_one_record_per_source():
    users, sources = make_users(5000)
    for u in np.unique(users)[:500]:
        src = sources[users == u]
        assert 1 <= len(src) <= 3 and len(set(src)) == len(src)


def test_lookalike_users_share_label_and_are_close():
    X, y, _ = make_data()
    users = lookalike_users(X, y, seed=0)
    sources = assign_sources(users, seed=0)
    sizes = np.bincount(users)
    assert sizes.max() <= 3 and (users >= 0).all()
    rng = np.random.default_rng(0)
    within, between = [], []
    for u in np.flatnonzero(sizes >= 2)[:300]:
        rows = np.flatnonzero(users == u)
        assert len(set(y[rows])) == 1 # same income label
        assert len(set(sources[rows])) == len(rows) # one record/source
        within.append(np.linalg.norm(X[rows[0]] - X[rows[1]]))
        between.append(np.linalg.norm(X[rows[0]] - X[rng.integers(len(y))]))
    assert np.mean(within) < 0.7 * np.mean(between) # much closer than random pairs


def test_delete_users_batch_retrains_each_shard_once():
    X, y, ids = make_data()
    users, sources = make_users(len(y))
    m = SISA(n_shards=5).fit(X, y, ids, user_ids=users, sources=sources)
    calls = []
    original = m._train_shard
    m._train_shard = lambda s: (calls.append(s), original(s))
    batch = [1, 2, 3, 4, 5, 6, 7, 8]
    m.delete_users(batch, source="source1")
    assert len(calls) == len(set(calls)) # no shard retrained twice
    all_ids = np.concatenate([sh["ids"] for sh in m.shards])
    gone = np.isin(users, batch) & (sources == "source1")
    kept = np.isin(users, batch) & (sources != "source1")
    assert not np.isin(ids[gone], all_ids).any() and np.isin(ids[kept], all_ids).all()

def test_each_user_lives_in_one_shard():
    X, y, ids = make_data()
    users, _ = make_users(len(y))
    m = SISA(n_shards=5).fit(X, y, ids, user_ids=users)
    for u in np.unique(users):
        assert len({m.shard_of[r] for r in ids[users == u].tolist()}) == 1


def test_shard_sizes_stay_balanced():
    X, y, ids = make_data()
    users, _ = make_users(len(y))
    m = SISA(n_shards=5).fit(X, y, ids, user_ids=users)
    sizes = [len(sh["ids"]) for sh in m.shards]
    assert max(sizes) - min(sizes) <= 3 # <=1 user's worth of records apart


def test_delete_user_retrains_one_shard_and_removes_everything():
    X, y, ids = make_data()
    users, _ = make_users(len(y))
    m = SISA(n_shards=5).fit(X, y, ids, user_ids=users)
    u = 7
    target = m.shard_of[int(ids[users == u][0])]
    before = [model.coef_.copy() for model in m.models]
    m.delete_user(u)
    for s, model in enumerate(m.models):
        assert np.array_equal(before[s], model.coef_) == (s != target)
    for sh in m.shards:
        assert not np.isin(sh["ids"], ids[users == u]).any()
    assert u not in m.records_of


def test_delete_user_is_exact():
    """retrained shard equals a fresh model trained on that shard without the user"""
    X, y, ids = make_data()
    users, _ = make_users(len(y))
    m = SISA(n_shards=5).fit(X, y, ids, user_ids=users)
    u = 7
    s = m.shard_of[int(ids[users == u][0])]
    shard_ids = m.shards[s]["ids"].copy()
    m.delete_user(u)
    keep = shard_ids[~np.isin(shard_ids, ids[users == u])]
    fresh = LogisticRegression(max_iter=1000, random_state=0).fit(X[keep], y[keep])
    assert np.allclose(m.models[s].coef_, fresh.coef_)


def test_delete_one_source_keeps_the_rest():
    X, y, ids = make_data()
    users, sources = make_users(len(y))
    m = SISA(n_shards=5).fit(X, y, ids, user_ids=users, sources=sources)
    # pick a user with records from at least two sources
    u = next(u for u in np.unique(users) if len(set(sources[users == u])) >= 2)
    src1 = ids[(users == u) & (sources == "source1")]
    other = ids[(users == u) & (sources != "source1")]
    m.delete_user(u, source="source1")
    all_ids = np.concatenate([sh["ids"] for sh in m.shards])
    assert not np.isin(src1, all_ids).any()
    assert np.isin(other, all_ids).all()
    assert sorted(m.records_of[u]) == sorted(other.tolist())


def test_unknown_or_repeated_user_is_harmless():
    X, y, ids = make_data()
    users, _ = make_users(len(y))
    m = SISA(n_shards=5).fit(X, y, ids, user_ids=users)
    m.delete_user(3)
    assert m.delete_user(3) == 0.0
    assert m.delete_user("nobody") == 0.0
    assert sum(len(sh["ids"]) for sh in m.shards) == len(ids) - (users == 3).sum()


def test_record_deletes_and_user_deletes_mix():
    """deleting one record directly and then the rest of that user still removes everything"""
    X, y, ids = make_data()
    users, _ = make_users(len(y))
    m = SISA(n_shards=5).fit(X, y, ids, user_ids=users)
    u = next(u for u in np.unique(users) if (users == u).sum() >= 2)
    first = int(ids[users == u][0])
    m.delete([first])
    m.delete_user(u)
    all_ids = np.concatenate([sh["ids"] for sh in m.shards])
    assert not np.isin(ids[users == u], all_ids).any()


def test_without_user_ids_nothing_changes():
    X, y, ids = make_data()
    m = SISA(n_shards=5).fit(X, y, ids)
    assert m.records_of is None
    try:
        m.delete_user(0)
        assert False, "should have raised"
    except ValueError:
        pass


def test_sliced_keeps_each_user_in_one_slice_and_stays_exact():
    X, y, ids = make_data()
    users, _ = make_users(len(y))
    m = SlicedSISA(n_shards=3, n_slices=4).fit(X, y, ids, user_ids=users)
    for sh in m.shards:
        sh_users = users[sh["ids"]]
        for u in np.unique(sh_users):
            assert len(set(sh["slice"][sh_users == u])) == 1
    u = 11
    s = m.shard_of[int(ids[users == u][0])]
    sh = m.shards[s]
    r = int(sh["slice"][users[sh["ids"]] == u][0])
    m.delete_user(u)
    assert m.last_restart == {s: r} # one shard, so one restart point
    via_checkpoint = m.models[s].coef_.copy()
    m._train_shard(s, start_slice=0)
    assert np.allclose(via_checkpoint, m.models[s].coef_)


def test_mlp_subclass_still_plugs_in():
    """MLPSISA (mia_mlp.py) overrides _train_shard, user-level deletion must still work with it"""
    from mia_mlp import MLPSISA
    cfg = dict(hidden=(16,), max_iter=20)
    X, y, ids = make_data(n=1500)
    users, _ = make_users(len(y))
    m = MLPSISA(cfg, n_shards=3).fit(X, y, ids, user_ids=users)
    m.delete_user(5)
    all_ids = np.concatenate([sh["ids"] for sh in m.shards])
    assert not np.isin(ids[users == 5], all_ids).any()
    assert m.predict(X[:10]).shape == (10,)


def test_other_strategies_refuse_user_ids():
    X, y, ids = make_data()
    users, _ = make_users(len(y))
    try:
        SISA(strategy="stratified").fit(X, y, ids, user_ids=users)
        assert False, "should have raised"
    except ValueError:
        pass


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)

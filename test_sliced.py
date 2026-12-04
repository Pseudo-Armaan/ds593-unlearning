import numpy as np
from sliced_sisa import SlicedSISA
from test_sisa import make_data, make_split
from sklearn.metrics import accuracy_score

def test_every_record_in_one_slice():
    X, y, ids = make_data()
    m = SlicedSISA(n_shards=3, n_slices=4).fit(X, y, ids)
    for sh in m.shards:
        assert len(sh["slice"]) == len(sh["ids"])
        counts = np.bincount(sh["slice"], minlength=4)
        assert counts.max() - counts.min() <= 1
        assert len(sh["checkpoints"]) == 4

def test_delete_from_last_slice_keeps_earlier_checkpoints():
    X, y, ids = make_data()
    m = SlicedSISA(n_shards=3, n_slices=4).fit(X, y, ids)
    s = 0; sh = m.shards[s]
    rid = int(sh["ids"][sh["slice"] == 3][0])
    before = [c.coef_.copy() for c in sh["checkpoints"]]
    m.delete([rid])
    assert m.last_restart == {0: 3}
    for r in range(3):
        assert np.array_equal(before[r], m.shards[0]["checkpoints"][r].coef_)

def test_checkpoint_unlearning_equals_retraining_from_scratch():
    #resuming from a checkpoint gives the same model as retraining the shard from scratch on the remaining records
    X, y, ids = make_data()
    m = SlicedSISA(n_shards=3, n_slices=4).fit(X, y, ids)
    sh = m.shards[1]
    rid = int(sh["ids"][sh["slice"] == 2][0])
    m.delete([rid])
    via_checkpoint = m.models[1].coef_.copy()
    m._train_shard(1, start_slice=0)
    assert np.allclose(via_checkpoint, m.models[1].coef_)

def test_accuracy_reasonable_and_one_slice_works():
    X, y, ids, Xte, yte = make_split()
    for R in (1, 4):
        m = SlicedSISA(n_shards=3, n_slices=R).fit(X, y, ids)
        assert accuracy_score(yte, m.predict(Xte)) > 0.75

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
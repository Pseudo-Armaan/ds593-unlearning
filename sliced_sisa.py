import copy
import time
import numpy as np
from sklearn.linear_model import SGDClassifier
from sisa import SISA, balanced_groups


class SlicedSISA(SISA):
    """each shard's records are split into n_slices slices,
       shard model is trained in steps, saving after each:

        step 1: train on slice 0                 -> checkpoint 0
        step 2: continue on slices 0-1           -> checkpoint 1
        (same thing basically)
        step R: continue on slices 0..R-1        -> final model

    to delete a record in slice r, restart from checkpoint r-1
    and redo only steps r..R. 
    """

    def __init__(self, n_shards=5, n_slices=4, epochs=10, strategy="random",
                 aggregation="vote", seed=0):
        super().__init__(n_shards=n_shards, strategy=strategy, aggregation=aggregation, seed=seed)
        self.n_slices = n_slices
        self.epochs = epochs
        #step r sees r/R of the data.
        self.epochs_per_step = max(1, round(2 * epochs / (n_slices + 1)))



    # ---------- training ----------

    def _assign_slices(self, s):
        """randomly split shard s's records into n_slices pretty much equal slices."""
        sh = self.shards[s]
        rng = np.random.default_rng([self.seed, s])
        n = len(sh["ids"])
        if self.user_of is None:
            sh["slice"] = np.empty(n, dtype=int)
            sh["slice"][rng.permutation(n)] = np.arange(n) % self.n_slices
        else:
            #each user's records go in one slice, so deleting a user still restarts from one checkpoint
            users = np.array([self.user_of[rid] for rid in sh["ids"].tolist()])
            sh["slice"] = balanced_groups(users, self.n_slices, rng)
        sh["checkpoints"] = []

    def _train_shard(self, s, start_slice=0):
        """train shard s from step `start_slice` onward.
        as in, start_slice=0 trains from scratch; start_slice=r resumes from checkpoint r-1."""
        sh = self.shards[s]
        if "slice" not in sh:
            #split it into slices during fit
            self._assign_slices(s)
        if len(np.unique(sh["y"])) < 2:
            raise ValueError(f"Shard {s} has only one class left; cannot train.")

        if start_slice == 0:
            model = SGDClassifier(loss="log_loss", average=True, random_state=self.seed)
            sh["checkpoints"] = []
        else:
            model = copy.deepcopy(sh["checkpoints"][start_slice - 1])
            sh["checkpoints"] = sh["checkpoints"][:start_slice]   #later checkpoints are now stale

        for r in range(start_slice, self.n_slices):
            X_r, y_r = sh["X"][sh["slice"] <= r], sh["y"][sh["slice"] <= r]   # slices 0..r
            for e in range(self.epochs_per_step):
                #shuffle with a fixed seed for each (shard, step, epoch) triple so retraining can be reproduced
                order = np.random.default_rng([self.seed, s, r, e]).permutation(len(y_r))
                model.partial_fit(X_r[order], y_r[order], classes=np.array([0, 1]))
            sh["checkpoints"].append(copy.deepcopy(model))

        self.models[s] = model



    # ---------- unlearning ----------

    def delete(self, del_ids):
        """for each affected shard, retrain from the checkpoint just before
        the first slice witgh a deleted record. 

        returns retrain time in seconds."""
        del_ids = [rid for rid in np.atleast_1d(del_ids).tolist() if rid in self.shard_of]

        affected = {}
        for rid in del_ids:
            affected.setdefault(self.shard_of.pop(rid), []).append(rid)

        restart_at = {}
        for s, rids in affected.items():
            sh = self.shards[s]
            gone = np.isin(sh["ids"], rids)
            restart_at[s] = int(sh["slice"][gone].min())#first affected slice
            for key in ("X", "y", "ids", "slice"):
                sh[key] = sh[key][~gone]

        start = time.perf_counter()
        for s, r in restart_at.items():
            self._train_shard(s, start_slice=r)
        self.last_restart = restart_at #for reporting/tests
        return time.perf_counter() - start


if __name__ == "__main__":
    from data import load_adult
    from baseline import evaluate

    X_train, X_test, y_train, y_test, ids = load_adult()
    rng = np.random.default_rng(0)
    to_delete = rng.choice(ids, size=50, replace=False)

    #only number of slices changes
    for n_slices in (1, 4, 8):
        model = SlicedSISA(n_shards=5, n_slices=n_slices, epochs=10).fit(X_train, y_train, ids)
        before = evaluate(model, X_test, y_test)
        times = [model.delete([rid]) for rid in to_delete]
        print(f"{n_slices} slice(s): {before} | average retrain per deletion: {np.mean(times):.4f} s")
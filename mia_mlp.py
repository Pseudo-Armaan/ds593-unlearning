"""Membership-inference experiment with a model that DOES memorize: an MLP.

Logistic regression barely memorizes individual records, so the attack scored
about 0.5 even before deletion. An unregularized MLP overfits its training data,
which gives the attack something to find. We then check whether each unlearning
method removes that signal:

    full retraining  -> exact, should drop to ~0.5
    SISA             -> exact, should drop to ~0.5
    fine-tuning      -> approximate, starts from weights that saw the deleted data

    python mia_mlp.py           # full run (about 10-20 minutes)
    python mia_mlp.py --quick   # small run to check everything works

Outputs: results/mia_mlp.csv and figures/fig4_mia_mlp.png/.pdf
Does not change any other file in the repo.
"""
import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

from baseline import FullRetrain
from data import load_adult
from mia import ShadowMIA
from sisa import SISA

warnings.filterwarnings("ignore", category=ConvergenceWarning)

FULL = dict(seeds=[0, 1, 2], n_train=10_000, n_delete=500, n_shards=5,
            hidden=(256, 256), max_iter=200, finetune_epochs=5)
QUICK = dict(seeds=[0], n_train=3_000, n_delete=200, n_shards=5,
             hidden=(128, 128), max_iter=60, finetune_epochs=3)


def make_mlp(seed, cfg):
    """No regularization and no early stopping, so the network overfits (memorizes)."""
    return MLPClassifier(hidden_layer_sizes=cfg["hidden"], alpha=0.0, max_iter=cfg["max_iter"],
                         early_stopping=False, n_iter_no_change=cfg["max_iter"],
                         random_state=seed)


# ---------- the three methods, with an MLP inside ----------

class MLPFullRetrain(FullRetrain):
    def __init__(self, cfg, seed=0):
        super().__init__(seed=seed)
        self.cfg = cfg

    def _train(self):
        self.model = make_mlp(self.seed, self.cfg).fit(self.X, self.y)


class MLPSISA(SISA):
    def __init__(self, cfg, n_shards=5, seed=0):
        super().__init__(n_shards=n_shards, aggregation="average", seed=seed)
        self.cfg = cfg

    def _train_shard(self, s):
        sh = self.shards[s]
        self.models[s] = make_mlp(self.seed, self.cfg).fit(sh["X"], sh["y"])


class MLPFineTune:
    """Approximate unlearning: remove the records, then keep training the SAME network
    for a few more epochs on the remaining data instead of starting over."""

    def __init__(self, cfg, seed=0):
        self.cfg, self.seed = cfg, seed

    def fit(self, X, y, ids):
        self.X, self.y, self.ids = X, y, ids
        self.model = make_mlp(self.seed, self.cfg).fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def delete(self, del_ids):
        keep = ~np.isin(self.ids, del_ids)
        self.X, self.y, self.ids = self.X[keep], self.y[keep], self.ids[keep]
        start = time.perf_counter()
        for _ in range(self.cfg["finetune_epochs"]):
            self.model.partial_fit(self.X, self.y)
        return time.perf_counter() - start


class _SISAShadow:
    """Shadow model for attacking SISA: the attacker mimics the target's architecture
    (same number of shards, probabilities averaged), as Shokri et al. assume."""

    def __init__(self, cfg, n_shards, seed):
        self.model = MLPSISA(cfg, n_shards, seed)

    def fit(self, X, y):
        self.model.fit(X, y, np.arange(len(y)))
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)


# ---------- experiment ----------

def run(cfg):
    X_train, X_test, y_train, y_test, _ = load_adult()
    rows = []
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed)
        # Train on a subset so the network memorizes and each run stays fast
        sub = rng.choice(len(y_train), size=min(cfg["n_train"], len(y_train)), replace=False)
        X, y = X_train[sub], y_train[sub]
        ids = np.arange(len(y))

        # Half the test set trains MLP shadow models; the other half is "never seen" data
        X_eval, X_shadow, y_eval, y_shadow = train_test_split(
            X_test, y_test, test_size=0.5, stratify=y_test, random_state=seed)
        # Two attackers, each with shadow models that mimic its target's architecture
        attack_single = ShadowMIA(n_shadow=5, shadow_factory=lambda s: make_mlp(s, cfg),
                                  seed=seed).fit(X_shadow, y_shadow)
        attack_sisa = ShadowMIA(n_shadow=5, shadow_factory=lambda s: _SISAShadow(cfg, cfg["n_shards"], s),
                                seed=seed).fit(X_shadow, y_shadow)

        del_ids = rng.choice(ids, size=cfg["n_delete"], replace=False)
        kept = np.setdiff1d(ids, del_ids)
        X_del, y_del = X[del_ids], y[del_ids]

        targets = [("full_retrain", 1, MLPFullRetrain(cfg, seed)),
                   ("fine_tune", 1, MLPFineTune(cfg, seed)),
                   ("sisa", cfg["n_shards"], MLPSISA(cfg, cfg["n_shards"], seed))]
        for name, S, model in targets:
            attack = attack_sisa if name == "sisa" else attack_single
            t0 = time.perf_counter()
            model.fit(X, y, ids)
            fit_s = time.perf_counter() - t0
            train_acc = accuracy_score(y, model.predict(X))
            test_acc = accuracy_score(y_eval, model.predict(X_eval))
            before = attack.evaluate(model, X_del, y_del, X_eval, y_eval)

            delete_s = model.delete(del_ids)
            after = attack.evaluate(model, X_del, y_del, X_eval, y_eval)
            kept_after = attack.evaluate(model, X[kept], y[kept], X_eval, y_eval)

            rows.append({"method": name, "n_shards": S, "seed": seed,
                         "train_acc": round(train_acc, 4), "test_acc": round(test_acc, 4),
                         "fit_s": round(fit_s, 2), "delete_s": round(delete_s, 2),
                         "auc_deleted_before": before["attack_auc"],
                         "auc_deleted_after": after["attack_auc"],
                         "auc_kept_after": kept_after["attack_auc"]})
            print(f"seed {seed} | {name:12s} train acc {train_acc:.3f} test acc {test_acc:.3f} | "
                  f"attack AUC on deleted: {before['attack_auc']:.3f} -> {after['attack_auc']:.3f} "
                  f"(kept: {kept_after['attack_auc']:.3f}) | delete {delete_s:.1f}s")
    return pd.DataFrame(rows)


def plot(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plots import BLUE, ORANGE, AQUA, REF, save

    labels = {"full_retrain": "Full retraining", "fine_tune": "Fine-tuning", "sisa": "SISA"}
    order = ["full_retrain", "fine_tune", "sisa"]
    series = [("auc_deleted_before", "Deleted records, before deletion", BLUE),
              ("auc_deleted_after", "Deleted records, after deletion", ORANGE),
              ("auc_kept_after", "Kept records, after deletion", AQUA)]
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (col, label, color) in enumerate(series):
        for j, meth in enumerate(order):
            v = df[df["method"] == meth][col]
            x = j + (i - 1) * 0.2
            ax.plot([x, x], [v.min(), v.max()], color=color, lw=2, alpha=0.5)
            ax.scatter(x, v.mean(), s=70, color=color, zorder=3, edgecolor="white", lw=1.5,
                       label=label if j == 0 else None)
    ax.axhline(0.5, color=REF, ls="--", lw=1.2, label="Random guess (0.5)")
    ax.set_xticks(range(3), [labels[m] for m in order])
    ax.set_ylabel("Attack AUC (vs never-seen records)")
    ax.set_title("MLP target: membership inference before and after unlearning",
                 loc="left", fontweight="bold")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "fig4_mia_mlp")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="small run to check everything works")
    args = parser.parse_args()
    cfg = QUICK if args.quick else FULL

    os.makedirs("results", exist_ok=True)
    df = run(cfg)
    df.to_csv("results/mia_mlp.csv", index=False)

    cols = ["train_acc", "test_acc", "auc_deleted_before", "auc_deleted_after", "auc_kept_after", "delete_s"]
    print("\n=== Mean over seeds ===")
    print(df.groupby("method")[cols].mean().round(3).to_string())
    print("\nSaved results/mia_mlp.csv")
    plot(df)

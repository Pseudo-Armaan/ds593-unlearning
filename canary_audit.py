"""Canary-based forgetting audit.

Why canaries: a typical Adult record looks like thousands of others, so no model has to
memorize it, and membership inference on typical records scores ~0.5 whether or not the
record was deleted. That says nothing about forgetting. The standard auditing fix
(Carlini et al. 2019, "The Secret Sharer"; Jagielski et al. 2020, "Auditing Differentially
Private Machine Learning") is to plant CANARIES: records the model can only get right by
memorizing them. Here a canary is a real profile with its income label FLIPPED.

    attack score  = the model's confidence in the canary's (flipped) label
    attack AUC    = inserted canaries vs matched canaries that were never inserted
                    (0.5 = cannot tell them apart, 1.0 = perfectly detected)

Experiment A: does each unlearning method erase the canaries?
    full retraining (exact), SISA (exact), fine-tuning (approximate), all MLPs.
    Attack before and after deleting the inserted canaries.

Experiment B: does deleting ONE source forget the person? (user-level SISA)
    Each canary user has 3 records, one per service (source1/2/3), all with the same
    flipped label. We attack their source1 record before deletion, after the user
    deletes only source1, and after they delete everything.
        lookalike users  the user's other records are near-copies of source1 (same person)
        random users     the user's other records are unrelated profiles (the control)

    python canary_audit.py           # full run (about 5-10 minutes)
    python canary_audit.py --quick   # small run to check everything works

Outputs: results/canary_methods.csv, results/canary_users.csv,
         figures/fig6_canary_audit.png/.pdf
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors

from data import load_adult
from mia_mlp import MLPFineTune, MLPFullRetrain, MLPSISA

warnings.filterwarnings("ignore", category=ConvergenceWarning)

FULL = dict(seeds=[0, 1, 2], n_train=10_000, n_canaries=100, n_shards=5,
            hidden=(256, 256), max_iter=200, finetune_epochs=5)
QUICK = dict(seeds=[0], n_train=3_000, n_canaries=60, n_shards=5,
             hidden=(128, 128), max_iter=60, finetune_epochs=3)
SOURCES = np.array(["source1", "source2", "source3"])


def canary_auc(model, X_in, y_in, X_out, y_out):
    """AUC of 'confidence in the canary label' for inserted vs never-inserted canaries."""
    s_in = model.predict_proba(X_in)[np.arange(len(y_in)), y_in]
    s_out = model.predict_proba(X_out)[np.arange(len(y_out)), y_out]
    truth = np.r_[np.ones(len(s_in)), np.zeros(len(s_out))]
    return round(roc_auc_score(truth, np.r_[s_in, s_out]), 4)


def training_subset(X_train, y_train, n, rng):
    sub = rng.choice(len(y_train), size=min(n, len(y_train)), replace=False)
    return X_train[sub], y_train[sub]


# ---------- Experiment A: methods ----------

def run_methods(data, cfg):
    X_train, X_test, y_train, y_test, _ = data
    rows = []
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed)
        X, y = training_subset(X_train, y_train, cfg["n_train"], rng)

        # Canaries come from the test set (never in training), labels flipped.
        # Half are inserted (members), half kept out as matched non-members.
        pick = rng.choice(len(y_test), size=2 * cfg["n_canaries"], replace=False)
        Xc, yc = X_test[pick], 1 - y_test[pick]
        n = cfg["n_canaries"]
        X_in, y_in, X_out, y_out = Xc[:n], yc[:n], Xc[n:], yc[n:]
        # Clean test set for accuracy, excluding canary profiles
        clean = np.setdiff1d(np.arange(len(y_test)), pick)

        X_all = np.vstack([X, X_in])
        y_all = np.concatenate([y, y_in])
        ids = np.arange(len(y_all))
        canary_ids = ids[len(y):]

        for name, model in [("full_retrain", MLPFullRetrain(cfg, seed)),
                            ("fine_tune", MLPFineTune(cfg, seed)),
                            ("sisa", MLPSISA(cfg, cfg["n_shards"], seed))]:
            model.fit(X_all, y_all, ids)
            before = canary_auc(model, X_in, y_in, X_out, y_out)
            acc_before = accuracy_score(y_test[clean], model.predict(X_test[clean]))
            model.delete(canary_ids)
            after = canary_auc(model, X_in, y_in, X_out, y_out)
            acc_after = accuracy_score(y_test[clean], model.predict(X_test[clean]))
            rows.append({"seed": seed, "method": name, "n_canaries": n,
                         "auc_before": before, "auc_after": after,
                         "test_acc_before": round(acc_before, 4),
                         "test_acc_after": round(acc_after, 4)})
            print(f"seed {seed} | {name:12s} canary AUC {before:.3f} -> {after:.3f} "
                  f"| test acc {acc_before:.3f} -> {acc_after:.3f}")
    return pd.DataFrame(rows)


# ---------- Experiment B: partial (per-source) deletion ----------

def make_canary_users(X_test, y_test, pool, n_users, lookalike, rng):
    """Build n_users canary users of 3 records each (source1/2/3), all labelled with the
    flipped label of the source1 profile. Returns X, y, user index (0..n_users-1), source."""
    used = set()
    nn = NearestNeighbors(n_neighbors=12).fit(X_test[pool])
    Xs, ys, us, ss = [], [], [], []
    order = rng.permutation(len(pool))
    u = 0
    for i in order:
        if u == n_users:
            break
        base = pool[i]
        if base in used:
            continue
        if lookalike:
            _, nb = nn.kneighbors(X_test[base][None, :])
            others = [pool[j] for j in nb[0] if pool[j] != base and pool[j] not in used][:2]
        else:
            free = [p for p in pool[rng.permutation(len(pool))[:20]] if p != base and p not in used]
            others = free[:2]
        if len(others) < 2:
            continue
        members = [base] + others
        used.update(members)
        label = 1 - y_test[base]                     # the user's "secret": a flipped label
        for src, rid in zip(SOURCES, members):
            Xs.append(X_test[rid]); ys.append(label); us.append(u); ss.append(src)
        u += 1
    return np.array(Xs), np.array(ys), np.array(us), np.array(ss), used


def run_users(data, cfg):
    X_train, X_test, y_train, y_test, _ = data
    rows = []
    for seed in cfg["seeds"]:
        for grouping in ("lookalike", "random"):
            rng = np.random.default_rng(seed)
            X, y = training_subset(X_train, y_train, cfg["n_train"], rng)
            n = cfg["n_canaries"]

            # Members (inserted) and non-members (never inserted), built the same way
            pool = rng.permutation(len(y_test))
            Xm, ym, um, sm, used = make_canary_users(X_test, y_test, pool[: len(pool) // 2], n,
                                                     grouping == "lookalike", rng)
            Xo, yo, _, so, _ = make_canary_users(X_test, y_test, pool[len(pool) // 2:], n,
                                                 grouping == "lookalike", rng)

            # Real people: one record each, one user each
            real_users = np.arange(len(y)) + n
            X_all = np.vstack([X, Xm])
            y_all = np.concatenate([y, ym])
            user_ids = np.concatenate([real_users, um])
            sources = np.concatenate([np.full(len(y), "source1"), sm])
            ids = np.arange(len(y_all))

            model = MLPSISA(cfg, cfg["n_shards"], seed).fit(X_all, y_all, ids,
                                                             user_ids=user_ids, sources=sources)
            m1, o1 = sm == "source1", so == "source1"
            auc = lambda: canary_auc(model, Xm[m1], ym[m1], Xo[o1], yo[o1])

            before = auc()
            model.delete_users(range(n), source="source1")
            after_source = auc()
            model.delete_users(range(n))
            after_user = auc()

            rows.append({"seed": seed, "grouping": grouping, "n_users": n,
                         "auc_before": before, "auc_after_source1_delete": after_source,
                         "auc_after_whole_user_delete": after_user})
            print(f"seed {seed} | {grouping:9s} users | AUC on source1 record: {before:.3f} "
                  f"-> delete source1 {after_source:.3f} -> delete whole user {after_user:.3f}")
    return pd.DataFrame(rows)


# ---------- figure ----------

def plot(methods, users):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plots import BLUE, ORANGE, AQUA, REF, save

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2))

    labels = {"full_retrain": "Full retraining", "sisa": "SISA", "fine_tune": "Fine-tuning"}
    order = ["full_retrain", "sisa", "fine_tune"]
    for i, (col, lab, c) in enumerate([("auc_before", "Before deletion", BLUE),
                                       ("auc_after", "After deletion", ORANGE)]):
        for j, m in enumerate(order):
            v = methods[methods["method"] == m][col]
            x = j + (i - 0.5) * 0.3
            a.plot([x, x], [v.min(), v.max()], color=c, lw=2, alpha=0.5)
            a.scatter(x, v.mean(), s=70, color=c, zorder=3, edgecolor="white", lw=1.5,
                      label=lab if j == 0 else None)
    a.set_xticks(range(3), [labels[m] for m in order])
    a.set_title("A. Which methods erase the canaries?", loc="left", fontweight="bold")

    steps = [("auc_before", "Before"), ("auc_after_source1_delete", "Deleted\nsource1 only"),
             ("auc_after_whole_user_delete", "Deleted\nwhole user")]
    for g, c, lab in [("lookalike", BLUE, "Lookalike records (same person)"),
                      ("random", AQUA, "Unrelated records (control)")]:
        d = users[users["grouping"] == g]
        mu = [d[col].mean() for col, _ in steps]
        b.plot(range(3), mu, marker="o", color=c, lw=2, label=lab)
    b.set_xticks(range(3), [s[1] for s in steps])
    b.set_title("B. Does deleting one source forget the person?", loc="left", fontweight="bold")

    for ax in (a, b):
        ax.axhline(0.5, color=REF, ls="--", lw=1.2)
        ax.set_ylim(0.4, 1.02)
        ax.set_ylabel("Canary attack AUC (0.5 = forgotten)")
    a.legend(loc="lower center", ncol=2)
    b.legend(loc="upper right")
    fig.tight_layout()
    save(fig, "fig6_canary_audit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="small run to check everything works")
    args = parser.parse_args()
    cfg = QUICK if args.quick else FULL
    os.makedirs("results", exist_ok=True)
    data = load_adult()

    print("=== Experiment A: which methods forget the canaries? ===")
    methods = run_methods(data, cfg)
    methods.to_csv("results/canary_methods.csv", index=False)

    print("\n=== Experiment B: partial (per-source) deletion, user-level SISA ===")
    users = run_users(data, cfg)
    users.to_csv("results/canary_users.csv", index=False)

    print("\n=== Mean over seeds ===")
    print(methods.groupby("method")[["auc_before", "auc_after", "test_acc_before", "test_acc_after"]]
          .mean().round(3).to_string())
    print()
    print(users.groupby("grouping")[["auc_before", "auc_after_source1_delete",
                                     "auc_after_whole_user_delete"]].mean().round(3).to_string())
    plot(methods, users)

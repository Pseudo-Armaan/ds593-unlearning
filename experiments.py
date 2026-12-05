"""Runs every experiment from the proposal and saves the results to results/.

    python experiments.py           # full run (a few minutes)
    python experiments.py --quick   # small run, just to check that everything works

Outputs
    results/speed_accuracy.csv  Experiments 1 + 2: deletion time and accuracy, one row per method/seed
    results/mia.csv             Experiment 3: membership-inference attack before/after deletion
    results/equivalence.csv     Check that SISA's retrained shard equals a model that never saw the record
    results/summary.csv         Experiments 1 + 2 averaged over seeds (what goes in the paper)
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from baseline import FineTune, FullRetrain, evaluate
from data import load_adult
from mia import ShadowMIA
from sisa import SISA

FULL = dict(
    seeds=[0, 1, 2, 3, 4],
    shard_counts=[1, 5, 10, 20, 50],
    strategies=["random", "stratified"],
    n_deletions=100,            # deletion requests, processed one at a time
    k_checkpoints=[1, 10, 100], # report total time after this many deletions
    mia_deletions=500,          # records deleted at once for the attack
    mia_shards=[5, 20],
)
QUICK = dict(
    seeds=[0],
    shard_counts=[1, 5, 20],
    strategies=["random", "stratified"],
    n_deletions=10,
    k_checkpoints=[1, 10],
    mia_deletions=200,
    mia_shards=[5],
)


def methods(seed, shard_counts, strategies):
    """(name, strategy, n_shards, constructor) for every method we compare."""
    yield "full_retrain", "-", 1, lambda: FullRetrain(seed=seed)
    yield "fine_tune", "-", 1, lambda: FineTune(seed=seed)
    for strat in strategies:
        for S in shard_counts:
            if S == 1 and strat == "stratified":
                continue  # one shard is the same whatever the strategy
            yield "sisa", strat, S, lambda S=S, strat=strat: SISA(n_shards=S, strategy=strat, seed=seed)


# ---------- Experiments 1 + 2: speed and accuracy ----------

def run_speed_accuracy(data, cfg):
    X_train, X_test, y_train, y_test, ids = data
    rows = []
    for seed in cfg["seeds"]:
        to_delete = np.random.default_rng(seed).choice(ids, size=cfg["n_deletions"], replace=False)
        for name, strat, S, make in methods(seed, cfg["shard_counts"], cfg["strategies"]):
            start = time.perf_counter()
            model = make().fit(X_train, y_train, ids)
            fit_time = time.perf_counter() - start
            before = evaluate(model, X_test, y_test)

            times = np.array([model.delete([rid]) for rid in to_delete])
            after = evaluate(model, X_test, y_test)

            row = {"method": name, "strategy": strat, "n_shards": S, "seed": seed,
                   "fit_time_s": fit_time, "mean_delete_s": times.mean()}
            for k in cfg["k_checkpoints"]:
                row[f"total_time_{k}_deletions_s"] = times[:k].sum()
            row.update({f"{m}_before": v for m, v in before.items()})
            row.update({f"{m}_after": v for m, v in after.items()})
            rows.append(row)
            print(f"seed {seed} | {name:12s} {strat:10s} S={S:<3d} "
                  f"delete {times.mean():.4f}s | acc {after['accuracy']:.4f} "
                  f"| minority recall {after['minority_recall']:.4f}")
    return pd.DataFrame(rows)


def summarize(df):
    metrics = ["mean_delete_s", "accuracy_after", "f1_after", "minority_recall_after"]
    summary = df.groupby(["method", "strategy", "n_shards"])[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{stat}" for m, stat in summary.columns]
    summary = summary.reset_index()
    full = summary.loc[summary["method"] == "full_retrain", "mean_delete_s_mean"].iloc[0]
    summary["speedup_vs_full_retrain"] = full / summary["mean_delete_s_mean"]
    return summary


# ---------- Experiment 3: membership inference ----------

def run_mia(data, cfg):
    X_train, X_test, y_train, y_test, ids = data
    rows = []
    for seed in cfg["seeds"]:
        # Half the test set trains the shadow models, the other half is "never seen" data.
        # The target model never trains on either half.
        X_eval, X_shadow, y_eval, y_shadow = train_test_split(
            X_test, y_test, test_size=0.5, stratify=y_test, random_state=seed)
        attack = ShadowMIA(n_shadow=5, seed=seed).fit(X_shadow, y_shadow)

        del_ids = np.random.default_rng(seed).choice(ids, size=cfg["mia_deletions"], replace=False)
        X_del, y_del = X_train[del_ids], y_train[del_ids]   # ids are row positions in X_train
        kept = np.setdiff1d(ids, del_ids)

        targets = [("full_retrain", "-", 1, FullRetrain(seed=seed)),
                   ("fine_tune", "-", 1, FineTune(seed=seed))]
        targets += [("sisa", "random", S, SISA(n_shards=S, seed=seed)) for S in cfg["mia_shards"]]

        for name, strat, S, model in targets:
            model.fit(X_train, y_train, ids)
            before = attack.evaluate(model, X_del, y_del, X_eval, y_eval)
            model.delete(del_ids)                      # all at once
            after = attack.evaluate(model, X_del, y_del, X_eval, y_eval)
            kept_after = attack.evaluate(model, X_train[kept], y_train[kept], X_eval, y_eval)
            rows.append({"method": name, "strategy": strat, "n_shards": S, "seed": seed,
                         "auc_deleted_before": before["attack_auc"],
                         "auc_deleted_after": after["attack_auc"],
                         "auc_kept_after": kept_after["attack_auc"],
                         "acc_deleted_before": before["attack_accuracy"],
                         "acc_deleted_after": after["attack_accuracy"]})
            print(f"seed {seed} | {name:12s} S={S:<3d} attack AUC on deleted records: "
                  f"before {before['attack_auc']:.3f} -> after {after['attack_auc']:.3f} "
                  f"(kept records: {kept_after['attack_auc']:.3f})")
    return pd.DataFrame(rows)


# ---------- Equivalence check ----------

def run_equivalence(data, cfg):
    """After a deletion, SISA's retrained shard model should be identical to a fresh model
    trained on that shard's original records minus the deleted one."""
    X_train, _, y_train, _, ids = data
    rows = []
    for seed in cfg["seeds"]:
        for S in [s for s in cfg["shard_counts"] if s > 1]:
            model = SISA(n_shards=S, seed=seed).fit(X_train, y_train, ids)
            rid = int(np.random.default_rng(seed).choice(ids))
            s = model.shard_of[rid]
            shard_ids_before = model.shards[s]["ids"].copy()
            other_coefs = [m.coef_.copy() for i, m in enumerate(model.models) if i != s]

            model.delete([rid])

            remaining = shard_ids_before[shard_ids_before != rid]
            fresh = LogisticRegression(max_iter=1000, random_state=seed).fit(
                X_train[remaining], y_train[remaining])
            new = model.models[s]
            others_same = all(np.array_equal(c, m.coef_) for c, m in
                              zip(other_coefs, [m for i, m in enumerate(model.models) if i != s]))
            rows.append({
                "seed": seed, "n_shards": S, "deleted_id": rid, "shard": s,
                "record_gone": all(rid not in sh["ids"] for sh in model.shards),
                "matches_fresh_model": bool(np.allclose(new.coef_, fresh.coef_)
                                            and np.allclose(new.intercept_, fresh.intercept_)),
                "max_weight_diff": float(np.abs(new.coef_ - fresh.coef_).max()),
                "other_shards_untouched": others_same,
            })
    df = pd.DataFrame(rows)
    ok = df[["record_gone", "matches_fresh_model", "other_shards_untouched"]].all().all()
    print(f"Equivalence check: {'PASSED' if ok else 'FAILED'} on {len(df)} deletions")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="small run to check everything works")
    args = parser.parse_args()
    cfg = QUICK if args.quick else FULL
    os.makedirs("results", exist_ok=True)

    data = load_adult()

    print("\n=== Experiments 1 + 2: deletion speed and accuracy ===")
    df = run_speed_accuracy(data, cfg)
    df.to_csv("results/speed_accuracy.csv", index=False)
    summary = summarize(df)
    summary.to_csv("results/summary.csv", index=False)

    print("\n=== Experiment 3: membership inference ===")
    run_mia(data, cfg).to_csv("results/mia.csv", index=False)

    print("\n=== Equivalence check ===")
    run_equivalence(data, cfg).to_csv("results/equivalence.csv", index=False)

    print("\n=== Summary (mean over seeds) ===")
    cols = ["method", "strategy", "n_shards", "mean_delete_s_mean", "speedup_vs_full_retrain",
            "accuracy_after_mean", "minority_recall_after_mean"]
    print(summary[cols].round(4).to_string(index=False))
    print("\nSaved CSVs to results/. Next: python plots.py")

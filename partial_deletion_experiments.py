"""
Two additional experiemtns regarding deleting a user who has several records, or only one source of them.

UCI Adult has one record per person, so users are simulated (see users.py): a company has
three services (source1 / source2 / source3), each user uses 1-3 of them, and each service
keeps one profile record per user. A user can delete all of their data, or all of their data
from one source.

    python partial_deletion_experiments.py           # full run
    python partial_deletion_experiments.py --quick   # small run to check that everything works

Experiment 1: deletion cost (using logistic regression)
    record-level sharding  records assigned to shards at random, so a user's records are
                           scattered and deleting the user retrains several shards
    user-level sharding    all of a user's records in one shard (fit(..., user_ids=...))
    full retraining        baseline
    for two kinds of request: delete the whole user, or only their source1 records.

Experiment 6: does deleting one source make the model forget the person? (MLP target)
    Attack the source1 records of target users (a) before deletion, (b) after deleting only
    source1, (c) after deleting the whole user, for both
    similar users: a user's records are similar profiles (same label, nearest neighbours) and
    random users: a user's records are unrelated people (the control)

Outputs
    results/user_deletion.csv    Experiment 1, one row per method/request/shard count/seed
    results/user_summary.csv     Experiment 1 averaged over seeds
    results/source_privacy.csv   Experiment 2, one row per grouping/seed
    figures/fig5_source_privacy.png/.pdf
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split

from baseline import FullRetrain, evaluate
from data import load_adult
from mia import ShadowMIA
from mia_mlp import MLPSISA, _SISAShadow, make_mlp
from sisa import SISA
from users import simulate_users

warnings.filterwarnings("ignore", category=ConvergenceWarning)

FULL = dict(
    seeds=[0, 1, 2],
    # Experiment 1
    shard_counts=[5, 10, 20, 50],
    n_requests=100,
    # Experiment 2
    mlp_train=10_000, 
    n_targets=500,
    mlp_shards=5,
    hidden=(256, 256),
    max_iter=200,
)
QUICK = dict(
    seeds=[0],
    shard_counts=[5, 20],
    n_requests=10,
    mlp_train=3_000,
    n_targets=200,
    mlp_shards=5,
    hidden=(128, 128),
    max_iter=60,
)


# ---------- Experiment 1: deletion cost ----------

def run_user_cost(data, cfg):
    X_train, X_test, y_train, y_test, ids = data
    rows = []
    for seed in cfg["seeds"]:
        user_ids, sources = simulate_users(X_train, y_train, related=True, seed=seed)
        rng = np.random.default_rng(seed)

        chosen = rng.choice(np.unique(user_ids[sources == "source1"]), size=cfg["n_requests"],
                            replace=False)

        for kind in ("whole_user", "one_source"):
            source = "source1" if kind == "one_source" else None
            reqs = [ids[(user_ids == u) & ((sources == source) if source else True)] for u in chosen]

            setups = [("full_retrain", 1, lambda: FullRetrain(seed=seed).fit(X_train, y_train, ids))]
            for S in cfg["shard_counts"]:
                setups.append(("record_level", S,
                               lambda S=S: SISA(n_shards=S, seed=seed).fit(X_train, y_train, ids)))
                setups.append(("user_level", S,
                               lambda S=S: SISA(n_shards=S, seed=seed).fit(
                                   X_train, y_train, ids, user_ids=user_ids, sources=sources)))

            for method, S, make in setups:
                model = make()
                touched, times = [], []
                for u, rids in zip(chosen, reqs):
                    if method == "full_retrain":
                        touched.append(1)
                        times.append(model.delete(rids))
                        continue
                    touched.append(len({model.shard_of[r] for r in rids.tolist()}))
                    if method == "user_level":
                        times.append(model.delete_user(u, source=source))
                    else:
                        times.append(model.delete(rids))
                after = evaluate(model, X_test, y_test)
                rows.append({"method": method, "n_shards": S, "request": kind, "seed": seed,
                             "records_per_request": np.mean([len(r) for r in reqs]),
                             "shards_retrained": np.mean(touched),
                             "mean_delete_s": np.mean(times),
                             **{f"{k}_after": v for k, v in after.items()}})
                print(f"seed {seed} | {kind:10s} | {method:12s} S={S:<3d} "
                      f"shards retrained {np.mean(touched):5.2f} | delete {np.mean(times):.4f}s "
                      f"| acc {after['accuracy']:.4f}")
    return pd.DataFrame(rows)


def summarize_user_cost(df):
    cols = ["records_per_request", "shards_retrained", "mean_delete_s",
            "accuracy_after", "minority_recall_after"]
    s = df.groupby(["request", "method", "n_shards"])[cols].mean().reset_index()
    full = s[s["method"] == "full_retrain"].set_index("request")["mean_delete_s"]
    s["speedup_vs_full_retrain"] = [full[r] / t for r, t in zip(s["request"], s["mean_delete_s"])]
    return s


# ---------- Experiment 2: deleting one source vs the whole user ----------

def run_source_privacy(data, cfg):
    X_train, X_test, y_train, y_test, _ = data
    rows = []
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed)
        sub = rng.choice(len(y_train), size=min(cfg["mlp_train"], len(y_train)), replace=False)
        X, y = X_train[sub], y_train[sub]
        ids = np.arange(len(y))

        X_eval, X_shadow, y_eval, y_shadow = train_test_split(
            X_test, y_test, test_size=0.5, stratify=y_test, random_state=seed)
        
        if cfg["mlp_shards"] > 1:
            shadow = lambda s: _SISAShadow(cfg, cfg["mlp_shards"], s)
        else:
            shadow = lambda s: make_mlp(s, cfg)
        attack = ShadowMIA(n_shadow=5, shadow_factory=shadow, seed=seed).fit(X_shadow, y_shadow)

        def auc(model, mask):
            return attack.evaluate(model, X[mask], y[mask], X_eval, y_eval)["attack_auc"]

        for grouping in ("lookalike", "random"):
            user_ids, sources = simulate_users(X, y, related=(grouping == "lookalike"), seed=seed)

            #target users: have a source1 record and at least one other record
            counts = np.bincount(user_ids)
            eligible = np.unique(user_ids[(sources == "source1") & (counts[user_ids] >= 2)])
            targets = rng.choice(eligible, size=min(cfg["n_targets"], len(eligible)), replace=False)
            is_target = np.isin(user_ids, targets)
            src1 = is_target & (sources == "source1")
            rest = is_target & (sources != "source1")

            # deleted record vs closest remaining record similarity?
            dists = []
            for u in targets:
                a = X[(user_ids == u) & (sources == "source1")][0]
                others = X[(user_ids == u) & (sources != "source1")]
                dists.append(np.linalg.norm(others - a, axis=1).min())

            model = MLPSISA(cfg, n_shards=cfg["mlp_shards"], seed=seed).fit(
                X, y, ids, user_ids=user_ids, sources=sources)
            before = auc(model, src1)
            model.delete_users(targets, source="source1")  
            after_source = auc(model, src1)
            rest_after_source = auc(model, rest) 
            model.delete_users(targets) 
            after_user = auc(model, src1)

            rows.append({"seed": seed, "grouping": grouping, "n_targets": len(targets),
                         "n_shards": cfg["mlp_shards"],
                         "dist_to_own_remaining_record": float(np.mean(dists)),
                         "auc_source1_before": before,
                         "auc_source1_after_source_delete": after_source,
                         "auc_other_sources_after_source_delete": rest_after_source,
                         "auc_source1_after_user_delete": after_user})
            print(f"seed {seed} | {grouping:9s} users | AUC on source1 records: before {before:.3f} "
                  f"-> after deleting source1 {after_source:.3f} -> after deleting whole user "
                  f"{after_user:.3f} | distance to own remaining record {np.mean(dists):.2f}")
    return pd.DataFrame(rows)


def plot_source_privacy(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plots import BLUE, ORANGE, AQUA, REF, save

    steps = [("auc_source1_before", "Before deletion", BLUE),
             ("auc_source1_after_source_delete", "After deleting source1 only", ORANGE),
             ("auc_source1_after_user_delete", "After deleting the whole user", AQUA)]
    labels = {"lookalike": "Lookalike users\n(related profiles)", "random": "Random users\n(control)"}
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (col, label, color) in enumerate(steps):
        for j, grouping in enumerate(["lookalike", "random"]):
            v = df[df["grouping"] == grouping][col]
            x = j + (i - 1) * 0.2
            ax.plot([x, x], [v.min(), v.max()], color=color, lw=2, alpha=0.5)
            ax.scatter(x, v.mean(), s=70, color=color, zorder=3, edgecolor="white", lw=1.5,
                       label=label if j == 0 else None)
    ax.axhline(0.5, color=REF, ls="--", lw=1.2, label="Random guess (0.5)")
    ax.set_xticks(range(2), [labels["lookalike"], labels["random"]])
    ax.set_ylabel("Attack AUC on deleted source1 records")
    ax.set_title("Deleting one source vs the whole user (MLP target)", loc="left", fontweight="bold")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "fig5_source_privacy")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="small run to check everything works")
    args = parser.parse_args()
    cfg = QUICK if args.quick else FULL
    os.makedirs("results", exist_ok=True)

    data = load_adult()

    print("\n=== Experiment 1: deleting users with several records ===")
    cost = run_user_cost(data, cfg)
    cost.to_csv("results/user_deletion.csv", index=False)
    summary = summarize_user_cost(cost)
    summary.to_csv("results/user_summary.csv", index=False)

    print("\n=== Experiment 2: deleting one source vs the whole user ===")
    privacy = run_source_privacy(data, cfg)
    privacy.to_csv("results/source_privacy.csv", index=False)
    plot_source_privacy(privacy)

    print("\n=== Experiment 1 summary (mean over seeds) ===")
    cols = ["request", "method", "n_shards", "records_per_request", "shards_retrained",
            "mean_delete_s", "speedup_vs_full_retrain", "accuracy_after"]
    print(summary[cols].round(4).to_string(index=False))

    print("\n=== Experiment 2 summary (mean over seeds) ===")
    cols = ["dist_to_own_remaining_record", "auc_source1_before", "auc_source1_after_source_delete",
            "auc_other_sources_after_source_delete", "auc_source1_after_user_delete"]
    print(privacy.groupby("grouping")[cols].mean().round(3).to_string())
    print("\nSaved CSVs to results/ and figures/fig5_source_privacy.png")
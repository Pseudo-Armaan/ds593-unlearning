"""Live demo: SISA machine unlearning on UCI Adult.

    python demo.py

Three made-up users (Armaan, Eric, Hiya) join the system. Each one contributes
many records with a profile the model would normally get "wrong": Armaan and Hiya
are labelled >50K where the model expects <=50K, Eric is labelled <=50K where it
expects >50K. All of a user's records
go into ONE shard (user-based sharding), so deleting a user retrains one shard.
You can then ask the model about each user, delete a user, and watch the model
forget them, with timing against full retraining and proof that it really forgot.
"""
import time

import numpy as np

from baseline import FullRetrain, evaluate
from data import load_adult
from sisa import SISA

N_SHARDS = 5
RECORDS_PER_USER = 150
MARGIN = 0.03  # how clearly the model must have learned each user before the demo starts
# name -> the label their records carry (1 = >50K, 0 = <=50K). Change freely.
USERS = {"Armaan": 1, "Eric": 0, "Hiya": 1}

BOLD, GREEN, RED, DIM, END = "\033[1m", "\033[92m", "\033[91m", "\033[2m", "\033[0m"


def line():
    print(DIM + "-" * 66 + END)


def label(p):
    return f"{GREEN}>50K{END}" if p >= 0.5 else f"{RED}<=50K{END}"


# ---------- users joining ----------

def add_user(model, X_u, y_u, ids_u, shard):
    """A new user's records all go into one shard; only that shard retrains."""
    sh = model.shards[shard]
    sh["X"] = np.vstack([sh["X"], X_u])
    sh["y"] = np.concatenate([sh["y"], y_u])
    sh["ids"] = np.concatenate([sh["ids"], ids_u])
    for rid in ids_u.tolist():
        model.shard_of[rid] = shard
    model._train_shard(shard)


def setup():
    print(f"\n{BOLD}Loading UCI Adult and training SISA ({N_SHARDS} shards)...{END}")
    X_train, X_test, y_train, y_test, ids = load_adult()
    model = SISA(n_shards=N_SHARDS, aggregation="average").fit(X_train, y_train, ids)
    # Snapshot each shard's model BEFORE any user joins, to prove forgetting later
    original = {s: (m.coef_.copy(), m.intercept_.copy()) for s, m in enumerate(model.models)}

    # Pick profiles from the test set that the model currently puts on the OTHER side
    # of the user's label, so learning the user visibly changes the prediction
    probs = model.predict_proba(X_test)[:, 1]
    rng = np.random.default_rng(7)
    pools = {1: list(rng.permutation(np.flatnonzero((probs > 0.30) & (probs < 0.47)))),  # model says <=50K
             0: list(rng.permutation(np.flatnonzero((probs > 0.53) & (probs < 0.70))))}  # model says >50K
    next_id = [int(ids.max()) + 1]

    def p_of(u):
        return model.predict_proba(u["profile"][None, :])[0, 1]

    def learned(u):
        # the model must clearly agree with the user's label (not just barely)
        return p_of(u) >= 0.5 + MARGIN if u["label"] == 1 else p_of(u) <= 0.5 - MARGIN

    def place(name, lab, shard):
        """Add a user with the next candidate profile."""
        profile = X_test[pools[lab].pop(0)]
        ids_u = np.arange(next_id[0], next_id[0] + RECORDS_PER_USER)
        next_id[0] += RECORDS_PER_USER
        add_user(model, np.repeat(profile[None, :], RECORDS_PER_USER, axis=0),
                 np.full(RECORDS_PER_USER, lab, dtype=int), ids_u, shard)
        return {"profile": profile, "ids": ids_u, "shard": shard, "label": lab, "deleted": False}

    users = {name: place(name, lab, shard) for shard, (name, lab) in enumerate(USERS.items())}

    # Users can nudge each other's predictions, so check them ALL together and
    # swap out any user the model hasn't clearly learned, until everyone is clear
    for _ in range(200):
        bad = [n for n, u in users.items() if not learned(u)]
        if not bad:
            break
        for n in bad:
            u = users[n]
            model.delete(u["ids"])
            if not pools[u["label"]]:
                del users[n]
                continue
            users[n] = place(n, u["label"], u["shard"])

    missing = [n for n in USERS if n not in users]
    if missing:
        print(f"{RED}Could not find a clear profile for {', '.join(missing)}; "
              f"try raising RECORDS_PER_USER at the top of demo.py.{END}")

    # Full-retraining baseline trained on exactly the same data
    X_all = np.vstack([X_train] + [np.repeat(u["profile"][None, :], RECORDS_PER_USER, axis=0)
                                   for u in users.values()])
    y_all = np.concatenate([y_train] + [np.full(RECORDS_PER_USER, u["label"], dtype=int)
                                        for u in users.values()])
    ids_all = np.concatenate([ids] + [u["ids"] for u in users.values()])
    baseline = FullRetrain().fit(X_all, y_all, ids_all)

    print(f"Training records: {len(ids):,} real people + {RECORDS_PER_USER} records each "
          f"for {', '.join(users)}")
    print(f"Test accuracy: {evaluate(model, X_test, y_test)['accuracy']:.4f}")
    return model, baseline, users, original, X_test, y_test


# ---------- menu actions ----------

def ask(model, users):
    line()
    print(f"{BOLD}What does the model predict for each user's profile?{END}\n")
    print(f"  {'User':8s} {'Their label':12s} {'Status':10s} {'Shard':6s} {'P(>50K)':9s} Prediction")
    for name, u in users.items():
        p = model.predict_proba(u["profile"][None, :])[0, 1]
        status = "deleted" if u["deleted"] else "in data"
        shard = "-" if u["deleted"] else str(u["shard"])
        true = ">50K" if u["label"] == 1 else "<=50K"
        print(f"  {name:8s} {true:12s} {status:10s} {shard:6s} {p:<9.3f} {label(p)}")
    line()


def shards(model, users):
    line()
    print(f"{BOLD}Shard status{END}\n")
    for s, sh in enumerate(model.shards):
        owners = [n for n, u in users.items() if not u["deleted"] and u["shard"] == s]
        extra = f"  <- {', '.join(owners)}'s records" if owners else ""
        print(f"  Shard {s}: {len(sh['ids']):,} records{extra}")
    line()


def forget(model, baseline, users, original, X_test, y_test):
    active = [n for n, u in users.items() if not u["deleted"]]
    if not active:
        print("Everyone has already been forgotten.")
        return
    name = input(f"\n{BOLD}Who wants to be forgotten?{END} ({' / '.join(active)}): ").strip().capitalize()
    if name not in active:
        print(f"'{name}' is not a current user.")
        return
    u = users[name]
    acc_before = evaluate(model, X_test, y_test)["accuracy"]
    p_before = model.predict_proba(u["profile"][None, :])[0, 1]
    others = {s: m.coef_.copy() for s, m in enumerate(model.models) if s != u["shard"]}

    line()
    print(f"{BOLD}Deletion request: {name} ({len(u['ids'])} records){END}\n")
    print(f"  Lookup: {name}'s records are in shard {u['shard']}")

    t_sisa = model.delete(u["ids"])
    t_full = baseline.delete(u["ids"])
    u["deleted"] = True
    print(f"  SISA retrained 1 of {N_SHARDS} shards in {BOLD}{t_sisa:.4f} s{END}")
    print(f"  Full retraining took {t_full:.4f} s  ->  SISA was {BOLD}{t_full / t_sisa:.1f}x faster{END}\n")

    p_after = model.predict_proba(u["profile"][None, :])[0, 1]
    print(f"  Prediction for {name}'s profile:  {p_before:.3f} {label(p_before)}  ->  "
          f"{p_after:.3f} {label(p_after)}\n")

    s = u["shard"]
    gone = not any(np.isin(sh["ids"], u["ids"]).any() for sh in model.shards)
    coef, intercept = original[s]
    same = np.allclose(model.models[s].coef_, coef) and np.allclose(model.models[s].intercept_, intercept)
    untouched = all(np.array_equal(c, model.models[i].coef_) for i, c in others.items())
    acc_after = evaluate(model, X_test, y_test)["accuracy"]

    tick = lambda ok: f"{GREEN}PASS{END}" if ok else f"{RED}FAIL{END}"
    print(f"{BOLD}  Proof it forgot:{END}")
    print(f"  [{tick(gone)}] {name}'s records found in 0 shards")
    print(f"  [{tick(same)}] Shard {s}'s model is identical to before {name} ever joined")
    print(f"  [{tick(untouched)}] Other {N_SHARDS - 1} shards were not touched")
    print(f"  [{tick(abs(acc_after - acc_before) < 0.01)}] Test accuracy {acc_before:.4f} -> {acc_after:.4f}")
    line()


def spread_user(model, baseline, X_test):
    """Backup for Q&A: a user whose records are spread over ALL shards.
    Deleting them retrains every shard, so SISA loses its speed advantage."""
    line()
    print(f"{BOLD}What if one user's records are spread across every shard?{END}\n")
    n = RECORDS_PER_USER
    start_id = max(max(model.shard_of), int(baseline.ids.max())) + 1
    ids_u = np.arange(start_id, start_id + n)
    X_u = np.repeat(X_test[0][None, :], n, axis=0)
    y_u = np.ones(n, dtype=int)

    # Deal the records out round-robin, so every shard gets some
    for s in range(N_SHARDS):
        part = np.arange(n) % N_SHARDS == s
        add_user(model, X_u[part], y_u[part], ids_u[part], s)
    baseline.X = np.vstack([baseline.X, X_u])
    baseline.y = np.concatenate([baseline.y, y_u])
    baseline.ids = np.concatenate([baseline.ids, ids_u])
    baseline._train()

    touched = len({model.shard_of[i] for i in ids_u.tolist()})
    print(f"  Guest's {n} records are spread over {touched} of {N_SHARDS} shards")
    t_sisa = model.delete(ids_u)
    t_full = baseline.delete(ids_u)
    print(f"  SISA had to retrain {BOLD}{touched} of {N_SHARDS} shards{END}: {t_sisa:.4f} s")
    print(f"  Full retraining: {t_full:.4f} s  ->  speed-up only {BOLD}{t_full / t_sisa:.1f}x{END}")
    print(f"\n  Takeaway: keep each user's records in one shard, so a deletion touches one shard.")
    line()


if __name__ == "__main__":
    model, baseline, users, original, X_test, y_test = setup()
    while True:
        print(f"\n{BOLD}[1]{END} Ask the model about our users   "
              f"{BOLD}[2]{END} Delete a user   {BOLD}[3]{END} Show shards   {BOLD}[q]{END} Quit")
        choice = input("> ").strip().lower()
        if choice == "1":
            ask(model, users)
        elif choice == "2":
            forget(model, baseline, users, original, X_test, y_test)
        elif choice == "3":
            shards(model, users)
        elif choice == "4":  # hidden: only for the Q&A question about spread-out users
            spread_user(model, baseline, X_test)
        elif choice in ("q", "quit", "exit"):
            break

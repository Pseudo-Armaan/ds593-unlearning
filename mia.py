import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score


def default_shadow(seed):
    return LogisticRegression(max_iter=1000, random_state=seed)


class ShadowMIA:
    def __init__(self, n_shadow=5, shadow_factory=default_shadow, seed=0):
        self.n_shadow = n_shadow
        self.shadow_factory = shadow_factory  
        self.seed = seed

    def fit(self, X_pool, y_pool):
        """Train shadow models and attack models on a pool disjoint from the target's training data."""
        rng = np.random.default_rng(self.seed)
        feats, is_member, classes = [], [], []

        for i in range(self.n_shadow):
            # Random 50/50 split of the pool: half trains the shadow, half stays unseen
            idx = rng.permutation(len(y_pool))
            half = len(idx) // 2
            inside, outside = idx[:half], idx[half:]

            shadow = self.shadow_factory(self.seed + i).fit(X_pool[inside], y_pool[inside])
            for part, label in ((inside, 1), (outside, 0)):
                feats.append(shadow.predict_proba(X_pool[part]))
                is_member.append(np.full(len(part), label))
                classes.append(y_pool[part])

        feats = np.concatenate(feats)
        is_member = np.concatenate(is_member)
        classes = np.concatenate(classes)

        # One attack model per true class, as in Shokri et al.
        self.attack_models = {}
        for c in np.unique(classes):
            mask = classes == c
            self.attack_models[c] = HistGradientBoostingClassifier(random_state=self.seed).fit(
                feats[mask], is_member[mask]
            )
        return self

    def score(self, target, X, y):
        """Membership score in [0, 1] for each record (higher = more likely a training member)."""
        probs = target.predict_proba(X)
        scores = np.zeros(len(y))
        for c, attack in self.attack_models.items():
            mask = y == c
            if mask.any():
                scores[mask] = attack.predict_proba(probs[mask])[:, 1]
        return scores

    def evaluate(self, target, X_in, y_in, X_out, y_out):
        """Attack a target on known members (in) vs non-members (out), using equal-sized samples.

        Random guessing gives accuracy 0.5 and AUC 0.5.
        """
        rng = np.random.default_rng(self.seed)
        n = min(len(y_in), len(y_out))
        pick_in = rng.choice(len(y_in), n, replace=False)
        pick_out = rng.choice(len(y_out), n, replace=False)

        s_in = self.score(target, X_in[pick_in], y_in[pick_in])
        s_out = self.score(target, X_out[pick_out], y_out[pick_out])
        scores = np.concatenate([s_in, s_out])
        truth = np.concatenate([np.ones(n), np.zeros(n)])

        return {
            "n_per_group": n,
            "attack_accuracy": round(accuracy_score(truth, scores >= 0.5), 4),
            "attack_auc": round(roc_auc_score(truth, scores), 4),
            "mean_score_in": round(float(s_in.mean()), 4),
            "mean_score_out": round(float(s_out.mean()), 4),
        }


if __name__ == "__main__":
    from sklearn.model_selection import train_test_split
    from data import load_adult
    from baseline import FullRetrain

    X_train, X_test, y_train, y_test, ids = load_adult()

    # Split the test set in half: one half stays as non-members for evaluation,
    # the other half is the shadow pool. The target never sees either half.
    X_eval, X_shadow, y_eval, y_shadow = train_test_split(
        X_test, y_test, test_size=0.5, stratify=y_test, random_state=0
    )
    print("Shadow pool:", X_shadow.shape[0], "Non-member eval set:", X_eval.shape[0])

    target = FullRetrain().fit(X_train, y_train, ids)
    mia = ShadowMIA(n_shadow=5).fit(X_shadow, y_shadow)

    print("\nAttack on the baseline (training records vs unseen records):")
    print(mia.evaluate(target, X_train, y_train, X_eval, y_eval))

    # Preview of Experiment 3: attack the same records before and after they are deleted
    rng = np.random.default_rng(0)
    del_ids = rng.choice(ids, size=500, replace=False)
    X_del, y_del = X_train[del_ids], y_train[del_ids]  # ids are row positions in X_train

    print("\nDeleted records, BEFORE deletion:")
    print(mia.evaluate(target, X_del, y_del, X_eval, y_eval))

    target.delete(del_ids)
    print("Deleted records, AFTER deletion:")
    print(mia.evaluate(target, X_del, y_del, X_eval, y_eval))

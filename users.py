"""
UCI Adult has one record per person, so we are simulating a company with three services (source1 / source2 / source3). 
Each user uses 1-3 of them and each service keeps one profile record per user, so a user has 1-3 records

Two ways to decide which records belong to the same user:
    related=True   similar users: a user's records are the most similar records in the
                   data, standing in for one person's profiles on different service
    related=False  random users: records grouped at random, meaning the "user" is really
                   several unrelated people. this is not implausible since certain information
                   on users is ascertained from their activity, so different usage patterns
                   on different services could result in different assumed traits
"""
import numpy as np
from sklearn.neighbors import NearestNeighbors

SOURCES = np.array(["source1", "source2", "source3"])


def random_users(n_records, seed):
    """group records at random into users of 1-3 records."""
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, len(SOURCES) + 1, size=n_records)
    sizes = sizes[: np.searchsorted(np.cumsum(sizes), n_records) + 1]
    user_ids = np.repeat(np.arange(len(sizes)), sizes)[:n_records]
    return user_ids[rng.permutation(n_records)]


def lookalike_users(X, y, seed, candidates=10):
    """group records into users of 1-3 records that share the income label and are each
    other's nearest neighbours"""
    rng = np.random.default_rng(seed)
    user_ids = np.full(len(y), -1)
    next_user = 0
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        k = min(candidates + 1, len(idx))
        _, neigh = NearestNeighbors(n_neighbors=k).fit(X[idx]).kneighbors(X[idx])
        for i in rng.permutation(len(idx)):
            if user_ids[idx[i]] >= 0:
                continue
            size = rng.integers(1, len(SOURCES) + 1)
            members = [idx[i]]
            for j in neigh[i]:
                if len(members) == size:
                    break
                if user_ids[idx[j]] < 0 and idx[j] != idx[i]:
                    members.append(idx[j])
            user_ids[members] = next_user
            next_user += 1
    return user_ids


def assign_sources(user_ids, seed):
    """give each of a user's records a different source, in random order."""
    rng = np.random.default_rng(seed)
    users, inverse, counts = np.unique(user_ids, return_inverse=True, return_counts=True)
    if counts.max() > len(SOURCES):
        raise ValueError("a user has more records than there are sources")
    order = np.argsort(inverse, kind="stable")
    starts = np.repeat(np.cumsum(counts) - counts, counts)
    position = np.empty(len(user_ids), dtype=int)
    position[order] = np.arange(len(user_ids)) - starts
    perms = np.array([rng.permutation(len(SOURCES)) for _ in range(len(users))])
    return SOURCES[perms[inverse, position]]


def simulate_users(X, y, related=True, seed=0):
    """returns (user_ids, sources), one value per record."""
    user_ids = lookalike_users(X, y, seed) if related else random_users(len(y), seed)
    return user_ids, assign_sources(user_ids, seed)
"""Exact finite-poset data for the open-world relational ICL study."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations

import numpy as np


TRUE, FALSE, UNKNOWN = 0, 1, 2
LABEL_NAMES = ("true", "false", "unknown")


def transitive_closure(mat: np.ndarray) -> np.ndarray:
    out = mat.copy()
    for k in range(out.shape[0]):
        out |= out[:, k, None] & out[None, k, :]
    return out


@lru_cache(maxsize=None)
def enumerate_posets(n: int) -> tuple[np.ndarray, ...]:
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    posets: list[np.ndarray] = []
    for bits in range(1 << len(pairs)):
        mat = np.eye(n, dtype=bool)
        for k, (i, j) in enumerate(pairs):
            if bits & (1 << k):
                mat[i, j] = True
        offdiag = ~np.eye(n, dtype=bool)
        if np.any(mat & mat.T & offdiag):
            continue
        if np.array_equal(transitive_closure(mat), mat):
            posets.append(mat)
    return tuple(posets)


def covers(mat: np.ndarray) -> tuple[tuple[int, int], ...]:
    n = mat.shape[0]
    out = []
    for i in range(n):
        for j in range(n):
            if i == j or not mat[i, j]:
                continue
            if not any(mat[i, k] and mat[k, j] for k in range(n) if k not in (i, j)):
                out.append((i, j))
    return tuple(out)


def ordered_pairs(n: int) -> tuple[tuple[int, int], ...]:
    return tuple((i, j) for i in range(n) for j in range(n) if i != j)


def canonical_poset_key(mat: np.ndarray) -> tuple[bool, ...]:
    """Return a permutation-invariant serialization of a labeled poset."""
    n = mat.shape[0]
    best: tuple[bool, ...] | None = None
    for perm in permutations(range(n)):
        relabeled = mat[np.ix_(perm, perm)]
        key = tuple(bool(x) for x in relabeled.reshape(-1))
        if best is None or key < best:
            best = key
    assert best is not None
    return best


def canonical_poset_id(mat: np.ndarray) -> int:
    """Stable integer identifier for the isomorphism class of a poset."""
    key = canonical_poset_key(mat)
    out = 0
    for bit in key:
        out = (out << 1) | int(bit)
    return out


def poset_iso_class_ids(posets: tuple[np.ndarray, ...]) -> tuple[int, ...]:
    keys = [canonical_poset_key(p) for p in posets]
    ordered = {key: i for i, key in enumerate(sorted(set(keys)))}
    return tuple(ordered[key] for key in keys)


def _to_matrix(n: int, facts: set[tuple[int, int]]) -> np.ndarray:
    m = np.zeros((n, n), dtype=bool)
    for i, j in facts:
        m[i, j] = True
    return m


def relation_label_open(
    n: int,
    facts_pos: set[tuple[int, int]],
    facts_neg: set[tuple[int, int]],
    query: tuple[int, int],
) -> int:
    r = transitive_closure(np.eye(n, dtype=bool) | _to_matrix(n, facts_pos))
    a, b = query
    if r[a, b]:
        return TRUE
    if r[b, a]:
        return FALSE
    rectangle = {(int(x), int(y)) for x in np.flatnonzero(r[:, a]) for y in np.flatnonzero(r[b, :])}
    if rectangle & facts_neg:
        return FALSE
    return UNKNOWN


def version_space(
    posets: tuple[np.ndarray, ...],
    facts_pos: set[tuple[int, int]],
    facts_neg: set[tuple[int, int]],
    query: tuple[int, int],
) -> tuple[int, int, float]:
    consistent = 0
    true = 0
    a, b = query
    for p in posets:
        if any(not p[i, j] for i, j in facts_pos):
            continue
        if any(p[i, j] for i, j in facts_neg):
            continue
        consistent += 1
        true += int(p[a, b])
    return consistent, true, (true / consistent if consistent else float("nan"))


def shortest_positive_path(mat: np.ndarray, a: int, b: int) -> int | None:
    if a == b:
        return 0
    frontier = {a}
    seen = {a}
    for depth in range(1, mat.shape[0] + 1):
        nxt = set()
        for x in frontier:
            for y in range(mat.shape[0]):
                if mat[x, y] and y not in seen:
                    if y == b:
                        return depth
                    nxt.add(y)
        seen |= nxt
        frontier = nxt
    return None


@dataclass(frozen=True)
class Episode:
    n: int
    mode: str
    facts_pos: tuple[tuple[int, int], ...]
    facts_neg: tuple[tuple[int, int], ...]
    query: tuple[int, int]
    label: int
    posterior_true: float
    target: int
    iso_key: int | None = None


def sample_episode(
    rng: np.random.Generator,
    posets: tuple[np.ndarray, ...],
    n: int,
    mode: str,
    target_label: int | None = None,
    max_tries: int = 5000,
) -> Episode | None:
    for _ in range(max_tries):
        p = posets[int(rng.integers(len(posets)))]
        all_q = ordered_pairs(n)
        q = all_q[int(rng.integers(len(all_q)))]
        a, b = q
        if mode in ("open_full", "closed_full"):
            cov = set(covers(p))
            if q in cov or (b, a) in cov:
                continue
            facts_pos = cov
            facts_neg: set[tuple[int, int]] = set()
        else:
            true_pairs = [(i, j) for i in range(n) for j in range(n) if i != j and p[i, j]]
            false_pairs = [(i, j) for i in range(n) for j in range(n) if i != j and not p[i, j]]
            true_pairs = [x for x in true_pairs if x != q and x != (b, a)]
            false_pairs = [x for x in false_pairs if x != q and x != (b, a)]
            n_pos, n_neg = 2, 3
            if len(true_pairs) < n_pos or len(false_pairs) < n_neg:
                continue
            chosen_pos = rng.choice(len(true_pairs), size=n_pos, replace=False)
            chosen_neg = rng.choice(len(false_pairs), size=n_neg, replace=False)
            facts_pos = {true_pairs[int(i)] for i in chosen_pos}
            facts_neg = {false_pairs[int(i)] for i in chosen_neg}
        if mode == "closed_full":
            label = TRUE if p[a, b] else FALSE
            post = float(p[a, b])
        else:
            label = relation_label_open(n, facts_pos, facts_neg, q)
            _, _, post = version_space(posets, facts_pos, facts_neg, q)
        if target_label is not None and label != target_label:
            continue
        return Episode(
            n=n,
            mode=mode,
            facts_pos=tuple(sorted(facts_pos)),
            facts_neg=tuple(sorted(facts_neg)),
            query=q,
            label=label,
            posterior_true=float(post),
            target=target_label if target_label is not None else label,
            iso_key=canonical_poset_id(p),
        )
    return None


def sample_paired_full(
    rng: np.random.Generator,
    posets: tuple[np.ndarray, ...],
    n: int,
    target_open_label: int | None = None,
    max_tries: int = 5000,
) -> tuple[Episode, Episode] | None:
    """Sample one prompt and return matched OPEN and CLOSED episodes."""
    for _ in range(max_tries):
        p = posets[int(rng.integers(len(posets)))]
        all_q = ordered_pairs(n)
        q = all_q[int(rng.integers(len(all_q)))]
        a, b = q
        cov = set(covers(p))
        if q in cov or (b, a) in cov:
            continue
        open_label = relation_label_open(n, cov, set(), q)
        if target_open_label is not None and open_label != target_open_label:
            continue
        _, _, post = version_space(posets, cov, set(), q)
        closed_label = TRUE if p[a, b] else FALSE
        base = dict(
            n=n,
            facts_pos=tuple(sorted(cov)),
            facts_neg=(),
            query=q,
            posterior_true=float(post),
            iso_key=canonical_poset_id(p),
        )
        return (
            Episode(mode="open_full", label=open_label, target=open_label, **base),
            Episode(mode="closed_full", label=closed_label, target=open_label, **base),
        )
    return None




def make_balanced_episodes(
    rng: np.random.Generator,
    posets: tuple[np.ndarray, ...],
    n: int,
    mode: str,
    n_per_label: int,
    labels: tuple[int, ...] = (TRUE, FALSE, UNKNOWN),
) -> list[Episode]:
    out: list[Episode] = []
    for label in labels:
        found = 0
        while found < n_per_label:
            ep = sample_episode(rng, posets, n, mode, target_label=label)
            if ep is None:
                break
            out.append(ep)
            found += 1
    return out


def make_balanced_pairs(
    rng: np.random.Generator,
    posets: tuple[np.ndarray, ...],
    n: int,
    n_per_label: int,
) -> list[tuple[Episode, Episode]]:
    out: list[tuple[Episode, Episode]] = []
    for label in (TRUE, FALSE, UNKNOWN):
        found = 0
        while found < n_per_label:
            pair = sample_paired_full(rng, posets, n, target_open_label=label)
            if pair is None:
                break
            out.append(pair)
            found += 1
    return out


def sample_paired_negative(
    rng: np.random.Generator,
    posets: tuple[np.ndarray, ...],
    n: int,
    target_open_label: int | None = None,
    n_neg: int = 2,
    required_pos_count: int | None = None,
    max_tries: int = 10000,
) -> tuple[Episode, Episode] | None:
    """Sample matched OPEN/CLOSED prompts with covers and explicit negatives."""
    for _ in range(max_tries):
        p = posets[int(rng.integers(len(posets)))]
        q = ordered_pairs(n)[int(rng.integers(len(ordered_pairs(n))))]
        a, b = q
        cov = set(covers(p))
        if required_pos_count is not None and len(cov) != required_pos_count:
            continue
        if q in cov or (b, a) in cov:
            continue
        closure = transitive_closure(np.eye(n, dtype=bool) | _to_matrix(n, cov))
        candidates = []
        for x, y in ordered_pairs(n):
            if (x, y) in (q, (b, a)):
                continue
            if not p[x, y] and not p[y, x] and not closure[x, y] and not closure[y, x]:
                candidates.append((x, y))
        if len(candidates) < n_neg:
            continue
        chosen = rng.choice(len(candidates), size=n_neg, replace=False)
        facts_neg = {candidates[int(i)] for i in chosen}
        open_label = relation_label_open(n, cov, facts_neg, q)
        if target_open_label is not None and open_label != target_open_label:
            continue
        _, _, post = version_space(posets, cov, facts_neg, q)
        closed_label = TRUE if p[a, b] else FALSE
        base = dict(
            n=n,
            facts_pos=tuple(sorted(cov)),
            facts_neg=tuple(sorted(facts_neg)),
            query=q,
            posterior_true=float(post),
            iso_key=canonical_poset_id(p),
        )
        return (
            Episode(mode="open_full_neg", label=open_label, target=open_label, **base),
            Episode(mode="closed_full_neg", label=closed_label, target=open_label, **base),
        )
    return None


def make_balanced_negative_pairs(
    rng: np.random.Generator,
    posets: tuple[np.ndarray, ...],
    n: int,
    n_per_label: int,
    n_neg: int = 2,
    required_pos_count: int | None = None,
) -> list[tuple[Episode, Episode]]:
    out: list[tuple[Episode, Episode]] = []
    for label in (TRUE, FALSE, UNKNOWN):
        found = 0
        while found < n_per_label:
            pair = sample_paired_negative(
                rng,
                posets,
                n,
                target_open_label=label,
                n_neg=n_neg,
                required_pos_count=required_pos_count,
            )
            if pair is None:
                break
            out.append(pair)
            found += 1
    return out


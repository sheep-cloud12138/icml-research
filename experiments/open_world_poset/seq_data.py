"""Tokenized synthetic epistemic-poset tasks for the tiny Transformer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .poset_data import (
    FALSE,
    TRUE,
    UNKNOWN,
    _to_matrix,
    canonical_poset_id,
    covers,
    enumerate_posets,
    ordered_pairs,
    relation_label_open,
    transitive_closure,
    version_space,
)


PAD, BOS, OPEN, CLOSED, FACT, QUERY, ARROW, NEG, EOS = range(9)
SYM_OFFSET = 9
MAX_SYMBOLS = 7
VOCAB_SIZE = SYM_OFFSET + MAX_SYMBOLS

TRAIN_CLASSES = tuple(i for i in range(16) if i not in {5, 8, 13, 14})
VAL_CLASSES = (5, 13)
TEST_CLASSES = (8, 14)
NEG_TEST_CLASSES = (12, 14)
NEG_VAL_CLASSES = (7, 8)


@dataclass(frozen=True)
class Template:
    n: int
    iso_key: int
    iso_class: int
    query: tuple[int, int]
    facts_pos: tuple[tuple[int, int], ...]
    facts_neg: tuple[tuple[int, int], ...]
    open_label: int
    closed_label: int
    posterior_true: float
    false_kind: str | None = None


@dataclass(frozen=True)
class Example:
    tokens: tuple[int, ...]
    label: int
    mode: int
    open_label: int
    closed_label: int
    posterior_true: float
    iso_class: int
    template_id: int
    n: int
    false_kind: str | None = None


def iso_class_map(posets: tuple[np.ndarray, ...]) -> dict[int, int]:
    keys = sorted({canonical_poset_id(p) for p in posets})
    return {key: i for i, key in enumerate(keys)}


def build_four_element_bank(posets: tuple[np.ndarray, ...]) -> list[Template]:
    class_id = iso_class_map(posets)
    bank: list[Template] = []
    for p in posets:
        cov = tuple(sorted(covers(p)))
        for q in ordered_pairs(p.shape[0]):
            if q in cov or (q[1], q[0]) in cov:
                continue
            open_label = relation_label_open(p.shape[0], set(cov), set(), q)
            _, _, posterior = version_space(posets, set(cov), set(), q)
            closed_label = TRUE if p[q[0], q[1]] else FALSE
            bank.append(
                Template(
                    n=p.shape[0],
                    iso_key=canonical_poset_id(p),
                    iso_class=class_id[canonical_poset_id(p)],
                    query=q,
                    facts_pos=cov,
                    facts_neg=(),
                    open_label=open_label,
                    closed_label=closed_label,
                    posterior_true=float(posterior),
                )
            )
    return bank


def _random_poset_five(rng: np.random.Generator) -> np.ndarray:
    n = 5
    order = rng.permutation(n)
    rank = np.empty(n, dtype=int)
    rank[order] = np.arange(n)
    mat = np.eye(n, dtype=bool)
    probability = float(rng.uniform(0.15, 0.8))
    for a in range(n):
        for b in range(n):
            if rank[a] < rank[b] and rng.random() < probability:
                mat[a, b] = True
    return transitive_closure(mat)


def build_five_element_bank(rng: np.random.Generator, n_posets: int = 4000) -> list[Template]:
    bank: list[Template] = []
    template_id = 0
    for _ in range(n_posets):
        p = _random_poset_five(rng)
        cov = tuple(sorted(covers(p)))
        if not cov:
            continue
        for q in ordered_pairs(5):
            if q in cov or (q[1], q[0]) in cov:
                continue
            open_label = relation_label_open(5, set(cov), set(), q)
            closed_label = TRUE if p[q[0], q[1]] else FALSE
            bank.append(
                Template(
                    n=5,
                    iso_key=canonical_poset_id(p),
                    iso_class=-1,
                    query=q,
                    facts_pos=cov,
                    facts_neg=(),
                    open_label=open_label,
                    closed_label=closed_label,
                    posterior_true=float("nan"),
                )
            )
            template_id += 1
    return bank


def _permute_template(
    template: Template, rng: np.random.Generator, shuffle_facts: bool = True
) -> tuple[tuple[tuple[int, int, bool], ...], tuple[int, int]]:
    perm = rng.permutation(template.n)
    facts = [(int(perm[a]), int(perm[b]), False) for a, b in template.facts_pos]
    facts += [(int(perm[a]), int(perm[b]), True) for a, b in template.facts_neg]
    facts = tuple(sorted(facts))
    if shuffle_facts:
        order = rng.permutation(len(facts))
        facts = tuple(facts[int(i)] for i in order)
    query = (int(perm[template.query[0]]), int(perm[template.query[1]]))
    return facts, query


def encode(
    template: Template,
    mode: int,
    rng: np.random.Generator,
    shuffle_facts: bool = True,
) -> Example:
    facts, query = _permute_template(template, rng, shuffle_facts=shuffle_facts)
    toks = [BOS, OPEN if mode == 0 else CLOSED]
    for a, b, is_negative in facts:
        toks.extend((FACT, SYM_OFFSET + a, NEG if is_negative else ARROW, SYM_OFFSET + b))
    toks.extend((QUERY, SYM_OFFSET + query[0], ARROW, SYM_OFFSET + query[1], EOS))
    label = template.open_label if mode == 0 else template.closed_label
    return Example(
        tokens=tuple(toks),
        label=label,
        mode=mode,
        open_label=template.open_label,
        closed_label=template.closed_label,
        posterior_true=template.posterior_true,
        iso_class=template.iso_class,
        template_id=id(template),
        n=template.n,
        false_kind=template.false_kind,
    )


def _eligible(bank: list[Template], classes: tuple[int, ...], mode: int, label: int) -> list[Template]:
    out = []
    for template in bank:
        if template.iso_class not in classes:
            continue
        actual = template.open_label if mode == 0 else template.closed_label
        if actual == label:
            out.append(template)
    return out


def balanced_examples(
    bank: list[Template],
    classes: tuple[int, ...],
    rng: np.random.Generator,
    n_open_per_label: int,
    n_closed_per_label: int,
) -> list[Example]:
    pools: dict[tuple[int, int], list[Template]] = {}
    for mode, labels in ((0, (TRUE, FALSE, UNKNOWN)), (1, (TRUE, FALSE))):
        for label in labels:
            pool = _eligible(bank, classes, mode, label)
            if not pool:
                raise ValueError(f"empty pool mode={mode} label={label} classes={classes}")
            pools[(mode, label)] = pool
    examples = []
    for label in (TRUE, FALSE, UNKNOWN):
        pool = pools[(0, label)]
        for _ in range(n_open_per_label):
            examples.append(encode(pool[int(rng.integers(len(pool)))], 0, rng))
    for label in (TRUE, FALSE):
        pool = pools[(1, label)]
        for _ in range(n_closed_per_label):
            examples.append(encode(pool[int(rng.integers(len(pool)))], 1, rng))
    order = rng.permutation(len(examples))
    return [examples[int(i)] for i in order]


def paired_examples(
    bank: list[Template],
    classes: tuple[int, ...],
    rng: np.random.Generator,
    n_per_open_label: int,
) -> list[tuple[Example, Example]]:
    out = []
    for label in (TRUE, FALSE, UNKNOWN):
        pool = _eligible(bank, classes, 0, label)
        for _ in range(n_per_open_label):
            template = pool[int(rng.integers(len(pool)))]
            perm = rng.permutation(template.n)
            facts = [(int(perm[a]), int(perm[b]), False) for a, b in template.facts_pos]
            facts += [(int(perm[a]), int(perm[b]), True) for a, b in template.facts_neg]
            facts = tuple(sorted(facts))
            order = rng.permutation(len(facts))
            facts = tuple(facts[int(i)] for i in order)
            query = (int(perm[template.query[0]]), int(perm[template.query[1]]))
            toks = [BOS]
            for a, b, is_negative in facts:
                toks.extend((FACT, SYM_OFFSET + a, NEG if is_negative else ARROW, SYM_OFFSET + b))
            toks.extend((QUERY, SYM_OFFSET + query[0], ARROW, SYM_OFFSET + query[1], EOS))
            meta = dict(
                open_label=template.open_label,
                closed_label=template.closed_label,
                posterior_true=template.posterior_true,
                iso_class=template.iso_class,
                template_id=id(template),
                n=template.n,
                false_kind=template.false_kind,
            )
            op = Example(tokens=tuple([BOS, OPEN] + toks[1:]), label=template.open_label, mode=0, **meta)
            cl = Example(tokens=tuple([BOS, CLOSED] + toks[1:]), label=template.closed_label, mode=1, **meta)
            out.append((op, cl))
    return out


def five_element_examples(
    bank: list[Template], rng: np.random.Generator, n_per_label: int
) -> list[Example]:
    out = []
    pools = {label: [t for t in bank if t.open_label == label] for label in (TRUE, FALSE, UNKNOWN)}
    for label in (TRUE, FALSE, UNKNOWN):
        pool = pools[label]
        for _ in range(n_per_label):
            out.append(encode(pool[int(rng.integers(len(pool)))], 0, rng))
    return out


def random_poset(n: int, rng: np.random.Generator) -> np.ndarray:
    order = rng.permutation(n)
    rank = np.empty(n, dtype=int)
    rank[order] = np.arange(n)
    mat = np.eye(n, dtype=bool)
    probability = float(rng.uniform(0.15, 0.8))
    for a in range(n):
        for b in range(n):
            if rank[a] < rank[b] and rng.random() < probability:
                mat[a, b] = True
    return transitive_closure(mat)


def labeled_poset_id(mat: np.ndarray) -> int:
    packed = np.packbits(mat.astype(np.uint8).reshape(-1))
    return int.from_bytes(packed.tobytes(), "big")


def templates_from_poset(
    p: np.ndarray,
    iso_class: int = -1,
    posets4=None,
    iso_key: int | None = None,
) -> list[Template]:
    n = p.shape[0]
    cov = tuple(sorted(covers(p)))
    out = []
    for q in ordered_pairs(n):
        if q in cov or (q[1], q[0]) in cov:
            continue
        open_label = relation_label_open(n, set(cov), set(), q)
        if posets4 is not None and n == 4:
            _, _, posterior = version_space(posets4, set(cov), set(), q)
        else:
            posterior = float("nan")
        out.append(
            Template(
                n=n,
                iso_key=(
                    iso_key
                    if iso_key is not None
                    else canonical_poset_id(p)
                    if n <= 4
                    else labeled_poset_id(p)
                ),
                iso_class=iso_class,
                query=q,
                facts_pos=cov,
                facts_neg=(),
                open_label=open_label,
                closed_label=TRUE if p[q[0], q[1]] else FALSE,
                posterior_true=float(posterior),
            )
        )
    return out


def build_random_size_bank(
    rng: np.random.Generator,
    n: int,
    n_posets: int,
    excluded_keys: set[int] | None = None,
) -> tuple[list[Template], set[int]]:
    excluded_keys = set() if excluded_keys is None else set(excluded_keys)
    seen: set[int] = set()
    bank: list[Template] = []
    attempts = 0
    while len(seen) < n_posets and attempts < n_posets * 30:
        attempts += 1
        p = random_poset(n, rng)
        key = labeled_poset_id(p)
        if key in seen or key in excluded_keys:
            continue
        seen.add(key)
        bank.extend(templates_from_poset(p, iso_key=key))
    return bank, seen


def multiscale_balanced_examples(
    bank: list[Template],
    sizes: tuple[int, ...],
    rng: np.random.Generator,
    open_per_label: int,
    closed_per_label: int,
) -> list[Example]:
    per_size_open = open_per_label // len(sizes)
    per_size_closed = closed_per_label // len(sizes)
    pools: dict[tuple[int, int, int], list[Template]] = {}
    for n in sizes:
        for mode, labels in ((0, (TRUE, FALSE, UNKNOWN)), (1, (TRUE, FALSE))):
            for label in labels:
                pool = [
                    t
                    for t in bank
                    if t.n == n
                    and (t.open_label if mode == 0 else t.closed_label) == label
                ]
                if not pool:
                    raise ValueError(f"empty multiscale pool n={n} mode={mode} label={label}")
                pools[(n, mode, label)] = pool
    examples = []
    for n in sizes:
        for label in (TRUE, FALSE, UNKNOWN):
            pool = pools[(n, 0, label)]
            for _ in range(per_size_open):
                examples.append(encode(pool[int(rng.integers(len(pool)))], 0, rng))
        for label in (TRUE, FALSE):
            pool = pools[(n, 1, label)]
            for _ in range(per_size_closed):
                examples.append(encode(pool[int(rng.integers(len(pool)))], 1, rng))
    order = rng.permutation(len(examples))
    return [examples[int(i)] for i in order]


def negative_templates_from_poset(
    p: np.ndarray,
    rng: np.random.Generator,
    repeats: int = 3,
    iso_class: int = -1,
    posets4=None,
) -> list[Template]:
    n = p.shape[0]
    cov = tuple(sorted(covers(p)))
    if len(cov) != 3:
        return []
    key = canonical_poset_id(p) if n == 4 else labeled_poset_id(p)
    closure = transitive_closure(np.eye(n, dtype=bool) | _to_matrix(n, cov))
    out = []
    for q in ordered_pairs(n):
        if q in cov or (q[1], q[0]) in cov:
            continue
        candidates = [
            (x, y)
            for x, y in ordered_pairs(n)
            if (x, y) not in (q, (q[1], q[0]))
            and not p[x, y]
            and not p[y, x]
            and not closure[x, y]
            and not closure[y, x]
        ]
        if len(candidates) < 2:
            continue
        for _ in range(repeats):
            chosen = rng.choice(len(candidates), size=2, replace=False)
            facts_neg = {candidates[int(i)] for i in chosen}
            open_label = relation_label_open(n, set(cov), facts_neg, q)
            if posets4 is not None and n == 4:
                _, _, posterior = version_space(posets4, set(cov), facts_neg, q)
            else:
                posterior = float("nan")
            out.append(
                Template(
                    n=n,
                    iso_key=key,
                    iso_class=iso_class,
                    query=q,
                    facts_pos=cov,
                    facts_neg=tuple(sorted(facts_neg)),
                    open_label=open_label,
                    closed_label=TRUE if p[q[0], q[1]] else FALSE,
                    posterior_true=float(posterior),
                    false_kind=(
                        None
                        if open_label != FALSE
                        else "reverse_path"
                        if closure[q[1], q[0]]
                        else "blocker"
                    ),
                )
            )
    return out


def build_negative_four_bank(
    posets4: tuple[np.ndarray, ...], rng: np.random.Generator, repeats: int = 6
) -> list[Template]:
    class_id = iso_class_map(posets4)
    bank = []
    for p in posets4:
        bank.extend(
            negative_templates_from_poset(
                p,
                rng,
                repeats=repeats,
                iso_class=class_id[canonical_poset_id(p)],
                posets4=posets4,
            )
        )
    return bank


def build_negative_random_bank(
    rng: np.random.Generator,
    n: int,
    n_posets: int,
    repeats: int = 3,
    excluded_keys: set[int] | None = None,
) -> tuple[list[Template], set[int]]:
    excluded_keys = set() if excluded_keys is None else set(excluded_keys)
    seen = set()
    bank = []
    attempts = 0
    while len(seen) < n_posets and attempts < n_posets * 100:
        attempts += 1
        p = random_poset(n, rng)
        if len(covers(p)) != 3:
            continue
        key = labeled_poset_id(p)
        if key in seen or key in excluded_keys:
            continue
        templates = negative_templates_from_poset(p, rng, repeats=repeats)
        if not templates:
            continue
        seen.add(key)
        bank.extend(templates)
    return bank, seen


def negative_balanced_examples(
    bank: list[Template],
    sizes: tuple[int, ...],
    rng: np.random.Generator,
    open_per_label: int,
    closed_per_label: int,
) -> list[Example]:
    return multiscale_balanced_examples(
        bank, sizes, rng, open_per_label, closed_per_label
    )

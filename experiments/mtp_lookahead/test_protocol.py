from __future__ import annotations

import torch

from pilot import ANSWER, NODE_OFFSET, Config, build_splits, make_orbit, make_path_star


def assert_unique_graphs(data) -> None:
    tokens = data.tokens.cpu()
    seen = {tuple(row.tolist()) for row in tokens}
    assert len(seen) == len(tokens)


def main() -> None:
    path = make_path_star(512, 123, arms=2, arm_len=4, decoy_parents=6)
    alternate_diff = (path.tokens != path.alternate_tokens).sum(dim=1)
    control_diff = (path.tokens != path.control_tokens).sum(dim=1)
    assert torch.all(alternate_diff == 1)
    assert torch.all(control_diff == 1)
    assert torch.all(
        (path.tokens[:, path.answer_start] == ANSWER).to(torch.int64) == 1
    )
    assert torch.all(
        path.candidate_first[:, 0] != path.candidate_first[:, 1]
    )
    assert_unique_graphs(path)

    orbit = make_orbit(512, 456, orbit_size=12, horizon=8)
    alternate_rule_diff = (
        orbit.tokens[:, 2 : 2 + 12] != orbit.alternate_tokens[:, 2 : 2 + 12]
    ).sum(dim=1)
    control_rule_diff = (
        orbit.tokens[:, 2 : 2 + 12] != orbit.control_tokens[:, 2 : 2 + 12]
    ).sum(dim=1)
    assert torch.all(alternate_rule_diff == 2)
    assert torch.all(control_rule_diff == 2)
    assert torch.all(
        orbit.future_nodes[:, 0] == orbit.alternate_future_nodes[:, 0]
    )
    assert torch.all(
        orbit.future_nodes[:, 1] != orbit.alternate_future_nodes[:, 1]
    )

    cfg = Config(
        task="path_star",
        train_size=2048,
        eval_size=128,
        probe_fit_size=128,
        probe_test_size=128,
        decoy_parents=6,
    )
    splits = build_splits(cfg)
    keys = [tuple(row.tolist()) for data in splits for row in data.tokens]
    assert len(keys) == len(set(keys))

    print("protocol checks passed")


if __name__ == "__main__":
    main()

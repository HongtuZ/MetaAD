import numpy as np
import pytest
import torch

from lead.policy.transfuser.dataloader.rl_replay import Replay
from lead.policy.transfuser.network.offline_rl import (
    Ensemble,
    actor_loss,
    backup,
    lower_bound,
    polyak,
)


def test_lcb_and_boundaries():
    q = torch.tensor([[1.0, 3.0], [4.0, 4.0], [-2.0, 6.0]])
    term = torch.tensor([False, True, False])
    trunc = torch.tensor([False, False, True])
    r = torch.tensor([1.0, -2.0, 0.5])
    torch.testing.assert_close(lower_bound(q, 1.0), torch.tensor([1.0, 4.0, -2.0]))
    torch.testing.assert_close(
        backup(r, term, trunc, q, 1.0, 1.0), torch.tensor([2.0, -2.0, 0.5])
    )
    torch.testing.assert_close(
        backup(r, term, trunc, q, 0.5, 1.0, True), torch.tensor([1.5, -2.0, -0.5])
    )


def test_td3bc_action_gradient_only():
    with pytest.raises(ValueError):
        Ensemble(2049, 1)
    torch.manual_seed(0)
    q = Ensemble(2049, 3, 32).requires_grad_(False)
    a = torch.ones(4, 8, 2, requires_grad=True)
    values = lower_bound(q(torch.randn(4, 2049), a), 1.0)
    objective, bc = actor_loss(a, a.detach(), values, 2.5)
    assert bc.item() == 0
    objective.backward()
    assert a.grad.abs().sum() > 0 and torch.isfinite(a.grad).all()
    assert all(x.grad is None for x in q.parameters())


def test_target_update():
    model = torch.nn.Linear(1, 1, bias=False)
    target = torch.nn.Linear(1, 1, bias=False).requires_grad_(False)
    with torch.no_grad():
        model.weight.fill_(4)
        target.weight.zero_()
    polyak(target, model, 0.25)
    assert target.weight.item() == 1


def test_shift_and_padding():
    replay = Replay.__new__(Replay)
    replay.history = 3
    x = {
        k: np.tile(np.arange(6, dtype=np.float32), (2, 1))
        for k in ("history_states", "scene_features", "history_actions")
    }
    x["history_mask"] = x["history_actions"] > 0
    w = replay.window(x, 1, 0, 1)
    assert w["history_mask"].tolist() == [False, False, False, True]
    assert w["history_actions"].tolist() == [0, 0, 0, 1]
    w = replay.window(x, 0, 4, 1)
    assert w["history_states"].tolist() == [1, 2, 3, 4, 5]
    assert w["history_actions"].tolist() == [2, 3, 4, 5]
    for t in (0, 2, 4):
        pair = replay.window(x, 0, t, 1)
        for k, cur in replay.window(x, 0, t).items():
            torch.testing.assert_close(pair[k][:-1], cur)
            torch.testing.assert_close(pair[k][1:], replay.window(x, 0, t + 1)[k])


def test_plain_planner_initialization():
    from lead.policy.transfuser.network.offline_rl import load_planner_weights

    actor = torch.nn.Module()
    actor.planning_decoder = torch.nn.Module()
    actor.planning_decoder.wp_decoder = torch.nn.Linear(3, 2)
    actor.planning_decoder.task_projection = torch.nn.Linear(3, 2)
    actor.radar_detector = torch.nn.Linear(2, 2)
    meta = actor.planning_decoder.task_projection.weight.detach().clone()
    plain = {
        k: torch.ones_like(v)
        for k, v in actor.state_dict().items()
        if "task_projection" not in k
    }
    assert load_planner_weights(actor, plain) == (4, 2)
    torch.testing.assert_close(actor.planning_decoder.task_projection.weight, meta)
    for k, v in plain.items():
        torch.testing.assert_close(actor.state_dict()[k], v)
    with pytest.raises(ValueError, match="Incompatible initial planner"):
        load_planner_weights(
            actor, {**plain, "planning_decoder.task_projection.weight": meta}
        )
    with pytest.raises(ValueError, match="Incompatible initial planner"):
        load_planner_weights(
            actor, {k: v for k, v in plain.items() if "wp_decoder" not in k}
        )
    assert load_planner_weights(actor, actor.state_dict()) == (6, 0)


def test_rebrac_waypoint_backup():
    from lead.policy.transfuser.network.offline_rl import waypoint_penalty

    a = torch.zeros(3, 8, 2)
    expert = torch.full_like(a, 2.0)
    penalty = waypoint_penalty(a, expert, 0.01)
    torch.testing.assert_close(penalty, torch.full((3,), 0.04))
    q = torch.tensor([[1.0, 3.0]]).repeat(3, 1)
    args = (torch.ones(3), torch.tensor([False, True, False]),
            torch.tensor([False, False, True]), q, 0.5, 1.0)
    torch.testing.assert_close(backup(*args, penalty=penalty), torch.tensor([1.48, 1., 1.]))
    torch.testing.assert_close(backup(*args, True, penalty=penalty), torch.tensor([1.48, 1., 1.48]))
    torch.testing.assert_close(backup(*args, penalty=penalty * 0), backup(*args))


def test_target_audit_retains_signed_extremes():
    from types import SimpleNamespace
    from scripts.common.rl_target_audit import summarize

    ds = SimpleNamespace(
        names=["A", "B"], logs=np.array([0, 1, 1]), times=np.array([7, 8, 9]),
        meta={"views": ["normal", "perturbed"]},
    )
    rows = np.array([[-41., 1., .1, 0., 1], [31., 2., .2, .1, 0], [0., 1., 0., 0., 0]])
    result = summarize(rows, np.array([2, 0, 1]), ds, 1)
    assert result["target_p50"] == 0 and result["abs_target_p50"] == 31
    assert result["abs_over_30"] == 2
    worst = result["extremes"][0]
    assert (worst["route"], worst["timestamp_us"], worst["view"], worst["target"]) == ("B",9,"perturbed",-41.)

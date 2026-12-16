"""Causal driving context and planning supervision."""

from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import torch
from py123d.api.scene.scene_api import SceneAPI
from py123d.datatypes import CustomModality, DynamicStateSE3, EgoStateSE3, Timestamp
from py123d.datatypes.metadata.log_metadata import LogMetadata
from py123d.datatypes.sensors.base_camera import Camera
from py123d.geometry import PoseSE3, Vector3D

from lead.api.py123d_log_api import CARLA_LINCOLN_MKZ_2020_METADATA
from lead.config import load_lead_config
from lead.log_reader import SceneLoader, SceneLoadingSpec
from lead.policy.transfuser.dataloader.dataset import TransfuserDataset
from lead.policy.transfuser.dataloader.features import build_driving_history
from lead.policy.transfuser.dataloader.sample import TransfuserTrainingSample
from lead.policy.transfuser.network.meta_planning_decoder import (
    MetaPlanningDecoder,
    focal_metric_loss,
)
from lead.policy.transfuser.transfuser import Transfuser


@pytest.fixture
def config():
    config = load_lead_config()
    config.training.optimization.use_mixed_precision_training = False
    config.policy.transfuser.apply_overrides(
        dict(
            use_planning_decoder=True,
            use_meta_planning_decoder=True,
            meta_history_length=3,
            meta_latent_dim=4,
            transfuser_token_dim=16,
            transfuser_num_bev_cross_attention_layers=1,
            use_radar_detection=False,
            use_semantic=False,
            use_depth=False,
            use_bev_semantic=False,
            detect_boxes=False,
        ),
    )
    return config


def test_history_from_log_excludes_anchor_action_and_left_pads(config, monkeypatch):
    scene = Mock(spec=SceneAPI)
    scene.log_name = "drive"
    scene.log_metadata = LogMetadata(
        dataset="lead", split="", log_name="drive", location="town"
    )
    scene.scene_metadata = None
    scene.get_box_detections_se3_at_iteration.return_value = None
    scene.get_traffic_light_detections_at_iteration.return_value = None
    metas, states = [], []
    for i in range(3):
        time = Timestamp.from_us(i * 50_000)
        pose = np.eye(4)
        pose[0, 3] = i
        metas.append(
            CustomModality(
                data=dict(
                    localized_ego_state_se3=pose,
                    target_point_indices={"3.25": 0},
                    steer=i / 10,
                    throttle=0.4,
                    brake=False,
                ),
                metadata=Mock(),
                timestamp=time,
            )
        )
        states.append(
            EgoStateSE3.from_center(
                center_se3=PoseSE3.identity(),
                metadata=CARLA_LINCOLN_MKZ_2020_METADATA,
                timestamp=time,
                dynamic_state_se3=DynamicStateSE3(
                    velocity=Vector3D(x=float(i + 1), y=0.0, z=0.0),
                    acceleration=Vector3D(x=0.0, y=0.0, z=0.0),
                    angular_velocity=Vector3D(x=0.0, y=0.0, z=0.0),
                ),
            )
        )
    scene.get_timestamp_at_iteration.return_value = states[-1].timestamp
    scene.get_ego_state_se3_at_iteration.return_value = states[-1]
    scene.get_custom_modality_at_iteration.return_value = metas[-1]
    scene.get_modality_between_timestamps.side_effect = [metas, states[:-1]]
    monkeypatch.setattr("lead.log_reader.scene_loader.get_scenes", lambda *_: [scene])
    loader = SceneLoader()
    loader._target_points_by_log["drive"] = np.array(
        [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]]
    )
    spec = SceneLoadingSpec.union(
        [SceneLoadingSpec(), SceneLoadingSpec(driving_history_length=3)]
    )
    data = loader.read(0, False, spec)
    c = config.policy.transfuser
    history = build_driving_history(data, config)
    np.testing.assert_array_equal(history["history_mask"], [False, True, True])
    np.testing.assert_allclose(history["history_actions"][:, 0], [0, 0, 0.1])
    np.testing.assert_allclose(
        history["history_states"][:, 0], np.arange(4) / c.max_speed_mps
    )
    np.testing.assert_allclose(
        history["history_states"][:, 1], np.array([0, 10, 9, 8]) / 200.0
    )
    config.training.data.read_from_cache_store = False
    dataset = TransfuserDataset(config, loader)
    part = dataset.get_sample_parts()["driving_history"]
    assert part.reads.driving_history_length == 6
    assert part.reads.lidar_tick_ages == tuple(range(5, 15))
    assert part.reads.radar_tick_ages == tuple(range(5, 15))
    assert part.reads.rgb_tick_ages == (5, 10)
    data.past_cameras = {}
    training = part.builds(data)
    np.testing.assert_array_equal(training["history_mask"], [False] * 4 + [True] * 2)
    np.testing.assert_array_equal(
        training["history_states"][-4:], history["history_states"]
    )
    samples = [
        TransfuserTrainingSample.from_outputs(dict(training, route_number=name))
        for name in ("a", "b", "a")
    ]
    batch = TransfuserTrainingSample.collate(samples)
    assert batch["trajectory_id"].tolist() == [0, 1, 0]
    assert batch["history_mask"].dtype == torch.bool
    assert batch["history_rgb"].shape == (
        3,
        2,
        3,
        c.final_image_height,
        c.final_image_width,
    )
    assert batch["history_lidar"].shape == (
        3,
        2,
        1,
        c.lidar_height_pixel,
        c.lidar_width_pixel,
    )
    assert not batch["history_sensor_mask"].any()


def test_focal_pairs_and_padding():
    z = torch.tensor(
        [[[0.0], [1.0]], [[2.0], [99.0]], [[3.0], [99.0]]], requires_grad=True
    )
    ids = torch.tensor([0, 0, 1])
    valid = torch.tensor([[True, True], [True, False], [True, False]])
    # Same-log pairs (0,1), (0,2), (1,2). All three contrast against 3.
    expected = (
        2 * np.sqrt(1.001) + np.sqrt(4.001) + 1 / 9.1 + 1 / 4.1 + 1 / 1.1
    ) / 3.001
    loss = focal_metric_loss(z, ids, valid)
    assert loss.item() == pytest.approx(expected)
    loss.backward()
    assert (z.grad[~valid] == 0).all()
    assert focal_metric_loss(z, ids, torch.zeros_like(valid)).item() == 0
    assert torch.isfinite(focal_metric_loss(z[:1], ids[:1], valid[:1]))


def test_causal_dynamics_and_every_query(config):
    config.policy.transfuser.meta_use_scene_context = False
    decoder = MetaPlanningDecoder(8, config)
    states, actions = torch.randn(2, 4, 7), torch.randn(2, 3, 3)
    valid = torch.tensor([[False, True, True], [False, False, False]])
    data = dict(
        history_states=states,
        history_actions=actions,
        history_mask=valid,
        trajectory_id=torch.arange(2),
    )
    losses = {}
    queries = decoder._planning_queries(2, data, losses)
    transitions = torch.cat((states[0, 1:-1], actions[0, 1:], states[0, 2:]), -1)
    z = decoder.task_context_encoder(transitions)
    expected = decoder.query[0] + decoder.task_projection(z.mean(0))
    torch.testing.assert_close(queries[0], expected)
    torch.testing.assert_close(queries[1], decoder.query[0])
    # The first valid step has no prior context. Only the second is supervised.
    prediction = decoder.dynamic_decoder(
        torch.cat((states[0, 2], z[0], actions[0, 2]), -1)
    )
    torch.testing.assert_close(
        losses["loss_meta_dynamic"], (prediction - states[0, 3]).square().mean()
    )
    assert losses["loss_meta_focal"].item() == 0  # only one non-empty window
    original, _ = decoder.encode_history(states, actions, valid)
    states[:, -1] += 10
    changed, _ = decoder.encode_history(states, actions, valid)
    torch.testing.assert_close(original[:, :-1], changed[:, :-1])
    valid.zero_()
    decoder._planning_queries(2, data, losses)
    assert all(loss.item() == 0 for loss in losses.values())


def test_window_pairs_and_online_consistency(config):
    decoder = MetaPlanningDecoder(8, config)
    states, actions = torch.randn(2, 7, 7), torch.randn(2, 6, 3)
    valid = torch.ones(2, 6, dtype=torch.bool)
    valid[0, :2] = False
    ids = torch.arange(2)
    losses = {}
    data = dict(
        history_states=states,
        history_actions=actions,
        history_mask=valid,
        trajectory_id=ids,
        scene_features=torch.rand(2, 3, 32),
    )
    queries = decoder._planning_queries(2, data, losses)
    fused = decoder.build_states(data)
    transitions = torch.cat((fused[:, :-1], actions, fused[:, 1:]), -1)
    z = decoder.task_context_encoder(transitions)
    first = torch.stack([z[0, 2], z[1, :3].mean(0)])
    second = z[:, 3:].mean(1)
    pooled = torch.stack([first, second], dim=1)
    expected = focal_metric_loss(pooled, ids, torch.ones(2, 2, dtype=torch.bool))
    torch.testing.assert_close(losses["loss_meta_focal"], expected)
    decoder.eval()
    online = decoder._planning_queries(
        2,
        dict(
            history_states=states[:, -4:],
            scene_features=data["scene_features"][:, -2:],
            history_actions=actions[:, -3:],
            history_mask=valid[:, -3:],
        ),
        {},
    )
    torch.testing.assert_close(queries, online)
    torch.testing.assert_close(
        queries, decoder.query + decoder.task_projection(second[:, None])
    )


def test_scene_alignment_for_default_two_windows(config):
    config.policy.transfuser.meta_history_length = 8
    decoder = MetaPlanningDecoder(8, config)
    # Capture ages 20, 15, 10, 5 and 0 cover state ages 16 to 0.
    captures = torch.randn(1, 5, 32)
    captures[:, 0].zero_()
    data = dict(history_states=torch.zeros(1, 17, 7), scene_features=captures)
    scene = decoder.build_states(data)[..., 7:]
    indices = [0] + [1] * 5 + [2] * 5 + [3] * 5 + [4]
    torch.testing.assert_close(scene, decoder.scene_projection(captures)[:, indices])
    assert not scene[:, 0].any()
    online = decoder.build_states(
        dict(
            history_states=data["history_states"][:, -9:],
            scene_features=captures[:, -3:],
        )
    )
    torch.testing.assert_close(scene[:, -9:], online[..., 7:])


def test_unicorn_weight_ratio(config):
    c = config.policy.transfuser
    assert c.meta_focal_loss_weight == pytest.approx(0.1)
    c.meta_unicorn_alpha = 0.2
    c.meta_dynamic_loss_weight = 2.0
    assert c.per_task_loss_weights(0)["loss_meta_focal"] == pytest.approx(0.5)
    c.meta_unicorn_alpha = 1.0
    with pytest.raises(ValueError, match="meta_unicorn_alpha"):
        c.per_task_loss_weights(0)


class _Backbone(torch.nn.Module):
    num_lidar_features = 8
    builds_bev_feature_grid = False

    def __init__(self):
        super().__init__()
        self.norm = torch.nn.BatchNorm2d(8)
        self.calls = []

    def forward(self, batch):
        self.calls.append((self.training, torch.is_grad_enabled()))
        rgb = batch["rgb"].float() / 255
        fused = torch.cat((rgb, batch["rasterized_lidar"]), dim=1)
        return self.norm(fused.repeat(1, 2, 1, 1)), None


def test_policy_losses_and_gradients(config, monkeypatch):
    monkeypatch.setattr(
        "lead.policy.transfuser.transfuser.TransfuserBackbone", lambda _: _Backbone()
    )
    c = config.policy.transfuser
    model = Transfuser(config)
    batch = dict(
        active_scenario_id=torch.tensor([-1, 3]),
        rgb=torch.randint(256, (2, 3, 4, 4), dtype=torch.uint8),
        rasterized_lidar=torch.rand(2, 1, 4, 4),
        speed=torch.rand(2),
        target_point=torch.rand(2, 2),
        previous_target_point=torch.rand(2, 2),
        next_target_point=torch.rand(2, 2),
        history_states=torch.rand(2, 7, 7),
        history_lidar=torch.rand(2, 2, 1, 4, 4),
        history_rgb=torch.randint(256, (2, 2, 3, 4, 4), dtype=torch.uint8),
        history_sensor_mask=torch.tensor([[False, True], [True, True]]),
        scene_targets=torch.tensor(
            [[1.0, 0.0, 1.0, 0.0, -1.0], [0.0, 1.0, 0.0, 1.0, 1.0]]
        ),
        history_actions=torch.rand(2, 6, 3),
        history_mask=torch.ones(2, 6, dtype=torch.bool),
        trajectory_id=torch.arange(2),
        brake=torch.zeros(2),
        target_speed=torch.rand(2),
        route=torch.rand(2, c.num_route_points_prediction, 2),
        future_waypoints=torch.rand(2, c.num_ego_pose_prediction, 2),
    )
    prediction = model(batch)
    assert model.backbone.calls == [(False, False), (False, False), (True, True)]
    assert model.backbone.norm.num_batches_tracked == 1
    assert not prediction.pooled_bev.requires_grad
    assert "scene_features" not in batch
    losses, _ = model.compute_loss(prediction, batch)
    weights = model.per_task_loss_weights(0)
    assert set(losses) == {key for key, value in weights.items() if value}
    assert {"loss_meta_focal", "loss_meta_dynamic"} <= set(losses)
    decoder = model.planning_decoder
    # The planner learns to use z, but cannot update the task encoder.
    planning = sum(v for k, v in losses.items() if not k.startswith("loss_meta_"))
    planning.backward()
    assert all(p.grad is None for p in decoder.task_context_encoder.parameters())
    assert all(p.grad is None for p in decoder.dynamic_decoder.parameters())
    assert decoder.task_projection.weight.grad.abs().sum() > 0
    model.zero_grad(set_to_none=True)
    for name in (
        "loss_meta_focal",
        "loss_meta_scene",
        "loss_meta_scenario",
        "loss_meta_dynamic",
    ):
        losses[name].backward(retain_graph=name != "loss_meta_dynamic")
        assert decoder.scene_projection[0].weight.grad.abs().sum() > 0
        assert model.backbone.norm.weight.grad is None
        assert decoder.task_projection.weight.grad is None
        assert decoder.query.grad is None
        assert all(
            p.grad.isfinite().all() and p.grad.abs().sum() > 0
            for p in decoder.task_context_encoder.parameters()
        )
        if name == "loss_meta_dynamic":
            assert all(
                p.grad.abs().sum() > 0 for p in decoder.dynamic_decoder.parameters()
            )
        model.zero_grad(set_to_none=True)

    model.eval()
    del batch["trajectory_id"], batch["scene_targets"], batch["active_scenario_id"]
    replay = model(batch)
    assert not replay.planning_losses
    cached = model._past_bev(batch)
    assert not cached[0, 0].any()
    del batch["history_rgb"], batch["history_lidar"], batch["history_sensor_mask"]
    model.backbone.calls.clear()
    online = model(dict(batch, history_bev_features=cached))
    assert len(model.backbone.calls) == 1
    torch.testing.assert_close(online.route, replay.route)
    torch.testing.assert_close(model._past_bev(batch), torch.zeros_like(cached))
    c.use_meta_planning_decoder = False
    assert c.driving_history_length == 0
    assert "loss_meta_dynamic" not in c.per_task_loss_weights(0)


def test_past_raster_is_aligned_to_capture_and_excludes_newer_sweeps(
    config, monkeypatch
):
    from lead.log_reader import SceneData
    from lead.policy.transfuser.dataloader import features

    c = config.policy.transfuser
    positions = np.zeros((7, 2))
    positions[5:] = [[1, 1], [1, 0]]
    yaws = np.zeros(7)
    yaws[5:] = np.pi / 2
    image = np.full((c.final_image_height, c.final_image_width, 3), 42, dtype=np.uint8)
    scene = Mock(
        spec=SceneData,
        past_ego_positions=positions,
        past_ego_yaws=yaws,
        lidar_sweeps={0: 0, 4: 4, 5: 5, 6: 6},
        radar_sweeps=None,
        past_cameras={5: [Mock(spec=Camera, image=image)]},
        rig_perturbation=None,
    )
    monkeypatch.setattr(
        features,
        "lidar_sweep_to_carla_ego_frame",
        lambda age: np.full((1, 3), age, dtype=float),
    )

    def accumulate(lidar, radar, pos, yaw, cfg):
        assert list(lidar) == [0, 1]
        assert lidar[0][0, 0] == 5 and lidar[1][0, 0] == 6
        np.testing.assert_allclose(pos, [[0, 0], [-1, 0]], atol=1e-7)
        np.testing.assert_allclose(yaw, 0)
        return np.array([[1.0, 0.0, 0.0]])

    monkeypatch.setattr(features, "accumulate_lidar_points", accumulate)
    history = features.build_scene_history(scene, config, 6)
    np.testing.assert_array_equal(history["history_sensor_mask"], [False, True])
    assert np.all(history["history_rgb"][1] == 42)
    assert history["history_lidar"][1].sum() > 0


def test_task_z_changes_with_traffic_without_ego_or_action_changes(config):
    decoder = MetaPlanningDecoder(8, config)
    data = dict(
        history_states=torch.zeros(4, 7, 7),
        history_actions=torch.zeros(4, 6, 3),
        history_mask=torch.ones(4, 6, dtype=torch.bool),
        scene_features=torch.zeros(4, 3, 32),
        trajectory_id=torch.arange(4),
        scene_targets=torch.full((4, 5), -1.0),
        active_scenario_id=torch.full((4,), -1),
    )
    data["scene_features"][1, :, 0] = 1
    data["scene_features"][2, -2, 1] = -0.6
    data["scene_features"][3, -1, 2] = 1
    states = decoder.build_states(data)
    assert states.shape == (4, 7, 71)
    z, _ = decoder.encode_history(states, data["history_actions"], data["history_mask"])
    # The anchor image cannot change any earlier state or embedding.
    torch.testing.assert_close(z[0, :-1], z[3, :-1])
    for i in (1, 2, 3):
        assert not torch.allclose(z[0, -1], z[i, -1])
    losses = {}
    queries = decoder._planning_queries(4, data, losses)
    assert losses["loss_meta_scene"].item() == 0
    assert losses["loss_meta_scenario"].item() == 0
    data["scene_targets"].fill_(1.0)
    torch.testing.assert_close(queries, decoder._planning_queries(4, data, losses))
    assert losses["loss_meta_scene"].item() > 0


def test_stream_sampler_preserves_order_view_and_shards(config, monkeypatch):
    from torch.utils.data import DataLoader

    config.training.data.read_from_cache_store = False
    config.policy.transfuser.meta_stream_training = True
    scenes = []
    for name in ("drive_a", "drive_b", "drive_c", "drive_d"):
        for i in reversed(range(83)):
            scene = Mock(spec=SceneAPI, log_name=name)
            scene.get_timestamp_at_iteration.return_value = Timestamp.from_us(
                (i + int(i >= 40)) * 250_000
            )
            scenes.append(scene)
    loader = MagicMock(spec=SceneLoader)
    loader.scenes = scenes
    loader.__len__.return_value = len(scenes)
    loader.has_perturbated_sensor_view.return_value = True
    dataset = TransfuserDataset(config, loader)
    part = dataset.get_sample_parts()["driving_history"]
    assert part.reads == SceneLoadingSpec(driving_history_length=6)
    seen = set()
    for rank in range(2):
        sampler = dataset.training_sampler(3, 2, rank)
        indices = list(sampler)
        assert len(indices) == len(sampler) == 165
        assert indices == list(sampler)
        assert sum(i.continues for i in indices) > 130
        for i, current in enumerate(indices):
            assert current.scene_id not in seen
            seen.add(current.scene_id)
            if i < 3:
                assert not current.continues
                continue
            previous = indices[i - 3]
            a, b = scenes[previous.scene_id], scenes[current.scene_id]
            consecutive = (
                a.log_name == b.log_name
                and b.get_timestamp_at_iteration(0).time_us
                - a.get_timestamp_at_iteration(0).time_us
                == 250_000
            )
            assert current.continues == consecutive
            if consecutive:
                assert current.perturb == previous.perturb
        sampler.set_epoch(1)
        assert list(sampler) != indices
        sampler.set_epoch(0)
        monkeypatch.setattr(
            dataset,
            "read_sample",
            lambda i, view: TransfuserTrainingSample(extras={"id": i, "view": view}),
        )
        batches = DataLoader(
            dataset, sampler=sampler, batch_size=3, collate_fn=dataset.collate_fn
        )
        for step, batch in enumerate(batches):
            expected = indices[step * 3 : (step + 1) * 3]
            assert batch["id"].tolist() == [i.scene_id for i in expected]
            assert batch["history_continues"].tolist() == [
                i.continues for i in expected
            ]
            assert batch["view"] == [
                "perturbated_view" if i.perturb else "normal_view" for i in expected
            ]
    config.training.data.loader_in_order = False
    with pytest.raises(ValueError, match="loader_in_order"):
        dataset.training_sampler(3, 2, 0)


def test_stream_reuses_detached_bev_and_resets_individual_rows(config, monkeypatch):
    monkeypatch.setattr(
        "lead.policy.transfuser.transfuser.TransfuserBackbone", lambda _: _Backbone()
    )
    config.policy.transfuser.meta_stream_training = True
    model = Transfuser(config)
    batch = dict(
        rgb=torch.randint(256, (2, 3, 4, 4), dtype=torch.uint8),
        rasterized_lidar=torch.rand(2, 1, 4, 4),
        speed=torch.rand(2),
        target_point=torch.rand(2, 2),
        previous_target_point=torch.rand(2, 2),
        next_target_point=torch.rand(2, 2),
        history_states=torch.rand(2, 7, 7),
        history_actions=torch.rand(2, 6, 3),
        history_mask=torch.ones(2, 6, dtype=torch.bool),
        trajectory_id=torch.arange(2),
        history_continues=torch.zeros(2, dtype=torch.bool),
    )
    model.prepare_training_history(batch)
    assert not batch["history_bev_features"].any()
    # A profiling forward must not advance history.
    model(batch)
    assert model._training_bev is None
    outputs = []
    model.backbone.calls.clear()
    for step in range(3):
        batch["rgb"].random_(256)
        batch["history_continues"] = torch.tensor([step > 0, step == 1])
        model.prepare_training_history(batch)
        pred = model(batch)
        model.update_training_history(batch, pred)
        outputs.append(pred.pooled_bev)
    assert len(model.backbone.calls) == 3
    past = batch["history_bev_features"]
    torch.testing.assert_close(past[0], torch.stack([outputs[0][0], outputs[1][0]]))
    assert not past[1].any()
    assert not past.requires_grad
    torch.testing.assert_close(model._training_bev[:, -1], outputs[-1])
    assert not any("_training_bev" in k for k in model.state_dict())
    sum(pred.planning_losses.values()).backward()
    assert model.planning_decoder.scene_projection[0].weight.grad.abs().sum() > 0
    assert model.backbone.norm.weight.grad is None

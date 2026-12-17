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
    for i in range(11):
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
        [SceneLoadingSpec(), SceneLoadingSpec(driving_history_length=15)]
    )
    data = loader.read(0, False, spec)
    c = config.policy.transfuser
    history = build_driving_history(data, config)
    np.testing.assert_array_equal(history["history_mask"], [False, True, True])
    np.testing.assert_allclose(history["history_actions"][:, 0], [0, 0, 0.5])
    np.testing.assert_allclose(
        history["history_states"][:, 0], np.array([0, 1, 6, 11]) / c.max_speed_mps
    )
    np.testing.assert_allclose(
        history["history_states"][:, 1], np.array([0, 10, 5, 0]) / 200.0
    )
    config.training.data.read_from_cache_store = False
    dataset = TransfuserDataset(config, loader)
    part = dataset.get_sample_parts()["driving_history"]
    assert part.reads.driving_history_length == 15
    assert part.reads.lidar_tick_ages == tuple(range(5, 20))
    assert part.reads.radar_tick_ages == tuple(range(5, 20))
    assert part.reads.rgb_tick_ages == (5, 10, 15)
    data.past_cameras = {}
    training = part.builds(data)
    np.testing.assert_array_equal(training["history_mask"], [False] * 3)
    np.testing.assert_array_equal(
        training["history_states"][-4:], history["history_states"]
    )
    samples = [
        TransfuserTrainingSample.from_outputs(dict(training, route_number=name))
        for name in ("a", "b", "a")
    ]
    batch = TransfuserTrainingSample.collate(samples)
    assert "aux_task_id" not in batch
    assert batch["history_mask"].dtype == torch.bool
    assert batch["history_rgb"].shape == (
        3,
        3,
        3,
        c.final_image_height,
        c.final_image_width,
    )
    assert batch["history_lidar"].shape == (
        3,
        3,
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


def _aux_data():
    return dict(
        aux_states=torch.rand(8, 4, 7),
        aux_actions=torch.rand(8, 3, 3),
        aux_mask=torch.ones(8, 3, dtype=torch.bool),
        aux_task_id=torch.arange(4).repeat_interleave(2),
        aux_rgb=torch.randint(256, (8, 4, 3, 4, 4), dtype=torch.uint8),
        aux_lidar=torch.rand(8, 4, 1, 4, 4),
    )


def test_memory_mask_and_independent_causal_auxiliary_objective(config):
    config.policy.transfuser.meta_use_scene_context = False
    decoder = MetaPlanningDecoder(8, config)
    states, actions = torch.randn(2, 4, 7), torch.randn(2, 3, 3)
    valid = torch.tensor([[False, True, True], [False, False, False]])
    data = dict(
        history_states=states,
        history_actions=actions,
        history_mask=valid,
        **_aux_data(),
    )
    original = torch.randn(2, 9, 16)
    losses = {}
    memory, mask = decoder._planning_memory(original, data, losses)
    assert memory.shape == (2, 10, 16)
    torch.testing.assert_close(memory[:, :-1], original)
    assert not mask[:, :-1].any()
    assert mask[:, -1].tolist() == [False, True]
    z, _ = decoder.encode_history(states, actions, valid)
    torch.testing.assert_close(
        memory[:, -1], decoder.task_token_norm(decoder.task_projection(z[:, -1]))
    )
    aux = data["aux_states"]
    controls = data["aux_actions"]
    pooled, seen = decoder.encode_history(aux, controls, data["aux_mask"])
    expected = focal_metric_loss(pooled[:, -1:], data["aux_task_id"], seen[:, -1:])
    torch.testing.assert_close(losses["loss_meta_focal"], expected)
    pred = decoder.dynamic_decoder(
        torch.cat((aux[:, :-1], pooled[:, :-1], controls), -1)
    )
    torch.testing.assert_close(
        losses["loss_meta_dynamic"], (pred[:, 1:] - aux[:, 2:]).square().mean()
    )
    aux[:, -1] += 10
    changed, _ = decoder.encode_history(aux, controls, data["aux_mask"])
    torch.testing.assert_close(pooled[:, :-1], changed[:, :-1])
    # Neither the independent targets nor their task IDs enter the planner.
    data["aux_task_id"] = data["aux_task_id"].roll(1)
    torch.testing.assert_close(
        (memory, mask), decoder._planning_memory(original, data, {})
    )
    decoder.eval()
    query = decoder.query.expand(2, -1, -1)
    result = decoder.transformer_decoder(query, memory, memory_key_padding_mask=mask)
    baseline = decoder.transformer_decoder(query, original)
    torch.testing.assert_close(result[1], baseline[1], atol=2e-6, rtol=1e-5)
    assert not torch.allclose(result[0], baseline[0])
    states[0, 0] = float("nan")
    actions[0, 0] += 100
    torch.testing.assert_close(
        (memory, mask), decoder._planning_memory(original, data, {})
    )


def test_default_history_stride_and_online_phase(config, monkeypatch):
    from lead.api.scene_data import DrivingStep, SceneData

    c = config.policy.transfuser
    c.meta_history_length = 16
    assert c.meta_history_ticks == 80
    assert c.meta_camera_ages(16) == tuple(range(0, 81, 5))
    points = (np.zeros(2),) * 3
    scene = SceneData(
        cameras=[],
        ego_state=Mock(spec=EgoStateSE3),
        previous_target_point=points[0],
        target_point=points[1],
        next_target_point=points[2],
        past_cameras=None,
    )
    monkeypatch.setattr(
        "lead.policy.transfuser.dataloader.features.carla_forward_speed", lambda _: 0.0
    )
    for tick in (0, 4, 5, 7, 80, 83, 137):
        scene.driving_history = tuple(
            DrivingStep(i, points, (i, 0, 0)) for i in range(max(0, tick - 80), tick)
        )
        history = build_driving_history(scene, config)
        valid = history["history_mask"]
        assert valid.sum() == min(tick // 5, 16)
        expected = list(range(tick - 5, max(-1, tick - 81), -5))[::-1]
        np.testing.assert_array_equal(history["history_actions"][valid, 0], expected)
        np.testing.assert_allclose(
            history["history_states"][:-1, 0][valid],
            np.asarray(expected) / c.max_speed_mps,
        )


def test_auxiliary_pool_spacing_pairs_and_reproducibility():
    from lead.policy.transfuser.dataloader.auxiliary import AuxiliaryWindowPool

    logs = np.repeat(np.arange(6), 90)
    times = np.tile(np.arange(90), 6) * 250_000
    times[40:90] += 250_000
    pool = AuxiliaryWindowPool(logs, times, 16, 4, 4)
    copies = AuxiliaryWindowPool(np.tile(logs, 2), np.tile(times, 2), 16, 4, 4)
    assert len(copies.groups) == len(pool.groups) == 6

    def read(indices):
        assert len(indices) == 17 and np.unique(logs[indices]).size == 1
        assert (np.diff(times[indices]) == 250_000).all()
        return {"frames": indices}

    seed = (42, 3, 0, 17)
    batch = pool.sample(seed, read)
    torch.testing.assert_close(batch, pool.sample(seed, read))
    frames = batch["frames"].numpy()
    assert not np.array_equal(
        frames, pool.sample((42, 3, 1, 17), read)["frames"].numpy()
    )
    assert len(set(logs[frames[:, 0]])) == 4
    for a, b in zip(frames[::2], frames[1::2], strict=True):
        assert logs[a[0]] == logs[b[0]]
        assert times[b[0]] - times[a[-1]] >= 1_000_000
    ids = batch["aux_task_id"]
    pairs = ids[:, None] == ids[None, :]
    assert pairs.triu(1).sum() == 4
    assert (~pairs).triu(1).sum() == 24
    with pytest.raises(ValueError, match="distinct training logs"):
        AuxiliaryWindowPool(logs[:90], times[:90], 16, 4, 2)


def test_scene_alignment_for_one_window(config):
    decoder = MetaPlanningDecoder(8, config)
    captures = torch.randn(1, 4, 32)
    data = dict(history_states=torch.zeros(1, 4, 7), scene_features=captures)
    scene = decoder.build_states(data)[..., 7:]
    torch.testing.assert_close(scene, decoder.scene_projection(captures))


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
        history_states=torch.rand(2, 4, 7),
        history_lidar=torch.rand(2, 3, 1, 4, 4),
        history_rgb=torch.randint(256, (2, 3, 3, 4, 4), dtype=torch.uint8),
        history_sensor_mask=torch.tensor([[False, True, True], [True, True, True]]),
        scene_targets=torch.tensor(
            [[1.0, 0.0, 1.0, 0.0, -1.0], [0.0, 1.0, 0.0, 1.0, 1.0]]
        ),
        history_actions=torch.rand(2, 3, 3),
        history_mask=torch.ones(2, 3, dtype=torch.bool),
        **_aux_data(),
        brake=torch.zeros(2),
        target_speed=torch.rand(2),
        route=torch.rand(2, c.num_route_points_prediction, 2),
        future_waypoints=torch.rand(2, c.num_ego_pose_prediction, 2),
    )
    prediction = model(batch)
    assert model.backbone.calls == [(False, False)] * 5 + [(True, True)]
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
    del batch["scene_targets"], batch["active_scenario_id"]
    batch = {k: v for k, v in batch.items() if not k.startswith("aux_")}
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
    history = features.build_scene_history(scene, config, 2)
    np.testing.assert_array_equal(history["history_sensor_mask"], [False, True])
    assert np.all(history["history_rgb"][1] == 42)
    assert history["history_lidar"][1].sum() > 0


def test_task_z_changes_with_traffic_without_ego_or_action_changes(config):
    decoder = MetaPlanningDecoder(8, config)
    data = dict(
        history_states=torch.zeros(4, 4, 7),
        history_actions=torch.zeros(4, 3, 3),
        history_mask=torch.ones(4, 3, dtype=torch.bool),
        scene_features=torch.zeros(4, 4, 32),
        aux_scene_features=torch.randn(8, 4, 32),
        **_aux_data(),
        scene_targets=torch.full((4, 5), -1.0),
        active_scenario_id=torch.full((4,), -1),
    )
    data["scene_features"][1, :, 0] = 1
    data["scene_features"][2, -2, 1] = -0.6
    data["scene_features"][3, -1, 2] = 1
    states = decoder.build_states(data)
    assert states.shape == (4, 4, 71)
    z, _ = decoder.encode_history(states, data["history_actions"], data["history_mask"])
    # The anchor image cannot change any earlier state or embedding.
    torch.testing.assert_close(z[0, :-1], z[3, :-1])
    for i in (1, 2, 3):
        assert not torch.allclose(z[0, -1], z[i, -1])
    losses = {}
    context = torch.randn(4, 5, 16)
    memory = decoder._planning_memory(context, data, losses)
    assert losses["loss_meta_scene"].item() == 0
    assert losses["loss_meta_scenario"].item() == 0
    data["scene_targets"].fill_(1.0)
    torch.testing.assert_close(memory, decoder._planning_memory(context, data, losses))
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
    assert part.reads == SceneLoadingSpec(driving_history_length=15)
    seen = set()
    for rank in range(2):
        sampler = dataset.training_sampler(3, 2, rank)
        indices = [draw.anchor for draw in sampler]
        assert len(indices) == len(sampler) == 165
        assert indices == [draw.anchor for draw in sampler]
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
        assert [draw.anchor for draw in sampler] != indices
        sampler.set_epoch(0)
        monkeypatch.setattr(
            dataset,
            "read_sample",
            lambda i, view: TransfuserTrainingSample(extras={"id": i, "view": view}),
        )
        monkeypatch.setattr(
            dataset, "_read_aux_window", lambda indices: {"frames": indices}
        )
        batches = DataLoader(
            dataset, sampler=sampler, batch_size=3, collate_fn=dataset.collate_fn
        )
        for step, batch in enumerate(batches):
            assert batch["aux_task_id"].tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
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
        history_states=torch.rand(2, 4, 7),
        history_actions=torch.rand(2, 3, 3),
        history_mask=torch.ones(2, 3, dtype=torch.bool),
        **_aux_data(),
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
        batch["history_mask"].fill_(True)
        batch["history_continues"] = torch.tensor([step > 0, step == 1])
        model.prepare_training_history(batch)
        pred = model(batch)
        model.update_training_history(batch, pred)
        outputs.append(pred.pooled_bev)
    assert model.backbone.calls == ([(False, False)] * 2 + [(True, True)]) * 3
    past = batch["history_bev_features"]
    torch.testing.assert_close(past[0, 1:], torch.stack([outputs[0][0], outputs[1][0]]))
    assert batch["history_mask"].tolist() == [
        [False, True, True],
        [False, False, False],
    ]
    assert not past[1].any()
    assert not past.requires_grad
    torch.testing.assert_close(model._training_bev[:, -1], outputs[-1])
    assert not any("_training_bev" in k for k in model.state_dict())
    sum(pred.planning_losses.values()).backward()
    assert model.planning_decoder.scene_projection[0].weight.grad.abs().sum() > 0
    assert model.backbone.norm.weight.grad is None


def test_frozen_bev_bypasses_both_backbone_paths(config, monkeypatch):
    c = config.policy.transfuser
    c.freeze_backbone = True
    c.frozen_bev_cache = "test"
    monkeypatch.setattr(
        "lead.policy.transfuser.transfuser.TransfuserBackbone", lambda _: _Backbone()
    )
    policy = Transfuser(config)
    policy.prepare_for_training()
    policy.eval().train()
    assert not policy.backbone.training
    assert not any(p.requires_grad for p in policy.backbone.parameters())
    batch = dict(
        cached_bev=torch.rand(2, 8, 4, 4).bfloat16(),
        speed=torch.rand(2),
        target_point=torch.rand(2, 2),
        previous_target_point=torch.rand(2, 2),
        next_target_point=torch.rand(2, 2),
        scene_features=torch.randn(2, 4, 32),
        history_states=torch.randn(2, 4, 7),
        history_actions=torch.randn(2, 3, 3),
        history_mask=torch.ones(2, 3, dtype=torch.bool),
        aux_states=torch.randn(8, 4, 7),
        aux_actions=torch.randn(8, 3, 3),
        aux_mask=torch.ones(8, 3, dtype=torch.bool),
        aux_task_id=torch.arange(4).repeat_interleave(2),
        aux_scene_features=torch.randn(8, 4, 32),
    )
    pred = policy(batch)
    (pred.route.square().mean() + sum(pred.planning_losses.values())).backward()
    assert not policy.backbone.calls
    assert policy.planning_decoder.task_projection.weight.grad.norm() > 0
    assert policy.planning_decoder.task_context_encoder[0].weight.grad.norm() > 0
    del batch["cached_bev"]
    with pytest.raises(ValueError, match="Missing cached BEV"):
        policy(batch)

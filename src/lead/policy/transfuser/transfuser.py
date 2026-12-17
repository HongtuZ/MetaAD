from __future__ import annotations

import typing
from collections.abc import Mapping
from dataclasses import dataclass, field

import jaxtyping as jt
import numpy as np
import torch
from py123d.datatypes.sensors.base_camera import CameraID

from lead.api.abstract_dataset import SizedDataset
from lead.api.abstract_policy import (
    AbstractPolicy,
    AuxiliaryLog,
    TaskLosses,
)
from lead.config import LeadConfig
from lead.config.policy.transfuser.transfuser_config import TransfuserConfig
from lead.log_reader import SceneData
from lead.log_reader.scene_loader import SceneLoader
from lead.policy.transfuser.dataloader.features import history_spec
from lead.policy.transfuser.dataloader.sample import TransfuserForwardBatch
from lead.policy.transfuser.network.bev_decoder import BEVDecoder
from lead.policy.transfuser.network.center_net_decoder import (
    CenterNetBoundingBoxPrediction,
    CenterNetDecoder,
)
from lead.policy.transfuser.network.meta_planning_decoder import MetaPlanningDecoder
from lead.policy.transfuser.network.perspective_decoder import PerspectiveDecoder
from lead.policy.transfuser.network.planning_decoder import PlanningDecoder
from lead.policy.transfuser.network.radar_detector import RadarDetector
from lead.policy.transfuser.network.transfuser_backbone import TransfuserBackbone
from lead.policy.transfuser.utils import precision
from lead.policy.transfuser.utils.gpu_augmentation import augment_rgb_batch

if typing.TYPE_CHECKING:
    from lead.policy.transfuser.visualization.feature_map_visualizer import (
        FeatureMapVisualizer,
    )
    from lead.policy.transfuser.visualization.ground_truth_visualizer import (
        GroundTruthVisualizer,
    )
    from lead.policy.transfuser.visualization.prediction_visualizer import (
        PredictionVisualizer,
    )


class Transfuser(AbstractPolicy[TransfuserForwardBatch, "Prediction"]):
    """TransFuser policy: image + LiDAR fusion backbone with task-specific decoders."""

    def __init__(self, lead_config: LeadConfig) -> None:
        super().__init__(lead_config)
        self.config = lead_config.policy.transfuser

        self.backbone = TransfuserBackbone(lead_config)
        self._training_bev: torch.Tensor | None = None
        self._training_valid: torch.Tensor | None = None

        if self.config.use_semantic:
            self.semantic_decoder = PerspectiveDecoder(
                lead_config=lead_config,
                in_channels=self.backbone.num_image_features,
                out_channels=self.config.num_semantic_classes,
                perspective_upsample_factor=self.backbone.perspective_upsample_factor,
                modality="semantic",
            )

        if self.config.use_depth:
            self.depth_decoder = PerspectiveDecoder(
                lead_config=lead_config,
                in_channels=self.backbone.num_image_features,
                out_channels=1,
                perspective_upsample_factor=self.backbone.perspective_upsample_factor,
                modality="depth",
            )

        if self.config.use_bev_semantic:
            self.bev_semantic_decoder = BEVDecoder(
                lead_config,
                self.config.num_bev_semantic_classes,
            )

        if self.config.detect_boxes:
            self.center_net_decoder = CenterNetDecoder(
                self.config.num_box_classes,
                lead_config,
            )

        if self.config.use_radar_detection:
            self.radar_detector = RadarDetector(
                bev_input_dim=self.backbone.num_lidar_features,
                lead_config=lead_config,
            )

        if self.config.use_planning_decoder:
            decoder = (
                MetaPlanningDecoder
                if self.config.use_meta_planning_decoder
                else PlanningDecoder
            )
            self.planning_decoder = decoder(
                input_bev_channels=self.backbone.num_lidar_features,
                lead_config=lead_config,
            )

    def train(self, mode: bool = True):
        super().train(mode)
        if self.config.freeze_backbone:
            self.backbone.eval()
        return self

    def augment_batch(self, batch: TransfuserForwardBatch) -> TransfuserForwardBatch:
        """Inherited, see superclass."""
        data_config = self.lead_config.training.data
        if not self.training or not data_config.use_color_augmentation:
            return batch
        if "rgb" in batch:
            batch["rgb"] = augment_rgb_batch(
                batch["rgb"],
                data_config.color_augmentation_probability,
            )
        return batch

    def prepare_training_history(self, batch: TransfuserForwardBatch) -> None:
        """Reset only rows that crossed a log, timestamp gap or epoch boundary."""
        if "history_continues" not in batch:
            return
        states = batch["history_states"]
        count = states.shape[1] - 1
        shape = (states.shape[0], count, 4 * self.backbone.num_lidar_features)
        history = self._training_bev
        valid = self._training_valid
        if history is None or history.shape != shape or history.device != states.device:
            history = states.new_zeros(shape)
            valid = torch.zeros_like(batch["history_mask"])
        assert valid is not None
        batch["history_mask"] = (
            batch["history_mask"] & valid & batch["history_continues"][:, None]
        )
        batch["history_bev_features"] = history.masked_fill(
            ~batch["history_continues"][:, None, None], 0
        )

    def update_training_history(
        self, batch: TransfuserForwardBatch, predictions: Prediction
    ) -> None:
        """Keep only pooled, detached inputs to the trainable scene projection."""
        if "history_continues" in batch:
            assert predictions.pooled_bev is not None
            valid = batch["history_mask"]
            self._training_valid = torch.cat(
                (valid[:, 1:], torch.ones_like(valid[:, :1])), dim=1
            )
            self._training_bev = torch.cat(
                (
                    batch["history_bev_features"][:, 1:],
                    predictions.pooled_bev.detach()[:, None],
                ),
                dim=1,
            )

    @staticmethod
    def _pool_bev(bev: torch.Tensor) -> torch.Tensor:
        """Keep the four spatial quadrants without a second perception network."""
        return (
            torch.nn.functional.adaptive_avg_pool2d(bev.detach(), (2, 2))
            .flatten(1)
            .float()
        )

    @torch.no_grad()
    def _past_bev(self, batch: TransfuserForwardBatch) -> torch.Tensor:
        """Replay logged captures with shared weights and fixed batch statistics."""
        if "history_bev_features" in batch:
            return batch["history_bev_features"]
        if "history_rgb" not in batch and not self.training:
            # The first online tick has no cached observations yet.
            states = batch["history_states"]
            count = states.shape[1] - 1
            return states.new_zeros(
                (states.shape[0], count, 4 * self.backbone.num_lidar_features)
            )
        features = []
        was_training = self.backbone.training
        self.backbone.eval()
        try:
            # Limit peak activation memory to one capture per sample.
            for index, rgb in enumerate(batch["history_rgb"].unbind(1)):
                inputs: TransfuserForwardBatch = {"rgb": rgb}
                if not self.config.LTF:
                    inputs["rasterized_lidar"] = batch["history_lidar"][:, index]
                bev, _ = self.backbone(inputs)
                features.append(self._pool_bev(bev))
        finally:
            self.backbone.train(was_training)
        return torch.stack(features, dim=1).masked_fill(
            ~batch["history_sensor_mask"][..., None], 0
        )

    @torch.no_grad()
    def _auxiliary_bev(self, batch: TransfuserForwardBatch) -> torch.Tensor:
        """Replay both segments independently, without updating backbone statistics."""
        rgb = batch["aux_rgb"]
        lidar = None if self.config.LTF else batch["aux_lidar"].flatten(0, 1)
        pooled = []
        was_training = self.backbone.training
        self.backbone.eval()
        try:
            # Bound activation memory independently of the auxiliary pool size.
            for start in range(0, rgb.size(0) * rgb.size(1), 16):
                inputs: TransfuserForwardBatch = {
                    "rgb": rgb.flatten(0, 1)[start : start + 16]
                }
                if lidar is not None:
                    inputs["rasterized_lidar"] = lidar[start : start + 16]
                bev, _ = self.backbone(inputs)
                pooled.append(self._pool_bev(bev))
        finally:
            self.backbone.train(was_training)
        return torch.cat(pooled).reshape(rgb.size(0), rgb.size(1), -1)

    def forward(self, batch: TransfuserForwardBatch) -> Prediction:
        auxiliary_log: AuxiliaryLog = {}
        planning_losses: TaskLosses = {}
        pred_route = pred_future_waypoints = pred_target_speed_distribution = (
            pred_target_speed_scalar
        ) = None
        pred_semantic = pred_depth = pred_bounding_box = pred_bev_semantic = None

        # Read past observations before the anchor can update batch statistics.
        use_scene = (
            self.config.driving_history_length and self.config.meta_use_scene_context
        )
        pooled_bev = None
        if "cached_bev" in batch:
            if (
                not self.config.freeze_backbone
                or self.config.use_depth
                or self.config.use_semantic
            ):
                raise ValueError(
                    "Cached BEV requires a frozen backbone and no image heads"
                )
            bev_features = batch["cached_bev"].to(
                dtype=self.lead_config.training.optimization.torch_dtype
            )
            image_features = None
            if use_scene:
                pooled_bev = batch["scene_features"][:, -1]
        else:
            if self.training and self.config.frozen_bev_cache:
                raise ValueError("Missing cached BEV for training sample")
            past = self._past_bev(batch) if use_scene else None
            if use_scene and self.training:
                batch = batch.copy()
                batch["aux_scene_features"] = self._auxiliary_bev(batch)
            bev_features, image_features = self.backbone(batch)
            if past is not None:
                pooled_bev = self._pool_bev(bev_features)
                batch = batch.copy()
                batch["scene_features"] = torch.cat((past, pooled_bev[:, None]), dim=1)

        # Radar detection
        radar_features = radar_predictions = None
        if self.config.use_radar_detection:
            radar_features, radar_predictions = self.radar_detector(bev_features, batch)

        # Planning heads
        if self.config.use_planning_decoder:
            planner_radar_features = radar_features
            planner_radar_predictions = radar_predictions
            if not self.config.use_radar_detection:
                planner_radar_features = planner_radar_predictions = None
            (
                pred_route,
                pred_future_waypoints,
                pred_target_speed_distribution,
                pred_target_speed_scalar,
            ) = self.planning_decoder(
                bev_features,
                planner_radar_features,
                planner_radar_predictions,
                batch,
                log=auxiliary_log,
                auxiliary_losses=planning_losses,
            )

        # Semantic segmentation forward pass
        if self.config.use_semantic:
            assert image_features is not None
            pred_semantic = self.semantic_decoder(
                batch,
                image_features,
                auxiliary_log,
            )

        # Depth estimation forward pass
        if self.config.use_depth:
            assert image_features is not None
            pred_depth = self.depth_decoder(batch, image_features, auxiliary_log)

        # Bounding box detection and BEV semantic segmentation forward pass,
        # the two heads reading the top-down BEV feature grid.
        if self.backbone.builds_bev_feature_grid:
            bev_feature_grid = self.backbone.top_down(bev_features)

            if self.config.detect_boxes:
                pred_bounding_box = self.center_net_decoder(
                    batch,
                    bev_feature_grid,
                    auxiliary_log,
                )

            if self.config.use_bev_semantic:
                pred_bev_semantic = self.bev_semantic_decoder(
                    bev_feature_grid,
                    auxiliary_log,
                )

        # Collect predictions
        return Prediction(
            # Planning prediction
            future_waypoints=pred_future_waypoints,
            target_speed_distribution=pred_target_speed_distribution,
            target_speed_scalar=pred_target_speed_scalar,
            route=pred_route,
            planning_losses=planning_losses,
            pooled_bev=pooled_bev,
            # CARLA perception prediction
            semantic=pred_semantic,
            depth=pred_depth,
            bounding_box=pred_bounding_box,
            bev_semantic=pred_bev_semantic,
            radar_features=radar_features,
            radar_predictions=radar_predictions,
            auxiliary_log=auxiliary_log,
        )

    def compute_loss(
        self,
        predictions: Prediction,
        batch: TransfuserForwardBatch,
    ) -> tuple[TaskLosses, AuxiliaryLog]:
        loss: TaskLosses = {}
        auxiliary_log = predictions.auxiliary_log
        if "history_continues" in batch:
            auxiliary_log["meta/stream_continuation"] = (
                batch["history_continues"].float().mean()
            )
        # Semantic segmentation loss
        if self.config.use_semantic:
            assert predictions.semantic is not None
            self.semantic_decoder.compute_loss(
                predictions.semantic,
                batch,
                loss,
                log=auxiliary_log,
            )

        # Depth estimation loss
        if self.config.use_depth:
            assert predictions.depth is not None
            self.depth_decoder.compute_loss(
                predictions.depth,
                batch,
                loss,
                log=auxiliary_log,
            )

        # BEV semantic segmentation loss
        if self.config.use_bev_semantic:
            assert predictions.bev_semantic is not None
            self.bev_semantic_decoder.compute_loss(
                predictions.bev_semantic,
                batch,
                loss,
                log=auxiliary_log,
            )

        # Bounding box detection loss
        if self.config.detect_boxes:
            assert predictions.bounding_box is not None
            self.center_net_decoder.compute_loss(
                data=batch,
                bounding_box_features=predictions.bounding_box,
                losses=loss,
                log=auxiliary_log,
            )

        # Radar detection loss
        if self.config.use_radar_detection:
            assert predictions.radar_predictions is not None
            self.radar_detector.compute_loss(
                pred=predictions.radar_predictions,
                data=batch,
                loss=loss,
                log=auxiliary_log,
            )

        # Planning loss
        if self.config.use_planning_decoder:
            loss.update(predictions.planning_losses)
            self.planning_decoder.compute_loss(
                data=batch,
                predictions=predictions,
                loss=loss,
                log=auxiliary_log,
            )

        return loss, auxiliary_log

    def build_features(self, scene_data: SceneData) -> Mapping[str, typing.Any]:
        from lead.policy.transfuser.dataloader.features import build_features

        return build_features(scene_data, self.lead_config)

    def features_to_batch(
        self,
        features: Mapping[str, typing.Any],
        device: torch.device,
    ) -> TransfuserForwardBatch:
        # The model consumes float tensors with a leading batch dimension; the
        # town stays a list of strings, as the training collate leaves it.
        batch: TransfuserForwardBatch = {
            "town": [features["town"]],
        }
        for key in (
            "rgb",
            "rasterized_lidar",
            "radar",
            "previous_target_point",
            "target_point",
            "next_target_point",
            "speed",
            "history_states",
            "history_lidar",
            "history_sensor_mask",
            "history_rgb",
            "history_actions",
            "history_mask",
        ):
            if key not in features:
                continue
            batch[key] = torch.as_tensor(
                np.asarray(features[key]),
                dtype={
                    "history_mask": torch.bool,
                    "history_sensor_mask": torch.bool,
                    "history_rgb": torch.uint8,
                }.get(key, torch.float32),
                device=device,
            )[None]
        return batch

    def get_policy_config(self) -> TransfuserConfig:
        """Inherited, see superclass."""
        return self.config

    def build_scene_loader(self) -> SceneLoader:
        """The loader over this policy's training scenes, reading what it ingests.

        Returns:
            The scene loader handed to this policy's dataset.
        """
        data = self.lead_config.training.data
        return SceneLoader(
            data.py123d_data_root,
            self.build_scene_filter(),
            perturbation_probability=data.sensor_perturbation_probability,
            target_point_pop_distance=self.config.target_point_pop_distance,
            past_tick_ages=self.config.past_lidar_tick_ages,
            tick_duration_us=round(1e6 / self.lead_config.expert.simulation.carla_fps),
            camera_ids=[CameraID(camera) for camera in self.config.input_cameras],
            history_spec=history_spec(
                self.config,
                self.config.driving_history_length,
                self.lead_config.expert.sensor_rig.use_radars,
            ),
        )

    def build_dataset(self) -> SizedDataset:
        """Build the TransFuser dataset; the cache store is opened per config."""
        from lead.policy.transfuser.dataloader.dataset import TransfuserDataset

        if self.config.posttrain_cache:
            from lead.policy.transfuser.dataloader.cached_dataset import (
                CachedPosttrainDataset,
            )
            from lead.policy.transfuser.dataloader.frozen_bev import backbone_digest

            return CachedPosttrainDataset(
                self.lead_config, backbone_digest(self.backbone)
            )

        dataset = TransfuserDataset(
            lead_config=self.lead_config,
            scene_loader=self.build_scene_loader(),
        )
        if dataset.frozen_store is not None:
            dataset.frozen_store.verify(self.backbone)
        return dataset

    def per_task_loss_weights(self, epoch: int) -> dict[str, float]:
        return self.config.per_task_loss_weights(epoch)

    def visualize_prediction(
        self,
        data: TransfuserForwardBatch,
        prediction: Prediction,
    ) -> PredictionVisualizer:
        """Build the visualizer of the model predictions for one sample.

        Args:
            data: Dictionary containing batched input data tensors.
            prediction: Model outputs to visualize.

        Returns:
            The prediction visualizer.
        """
        # Imported here: the visualization package imports the evaluation
        # policy runner, which imports this module.
        from lead.policy.transfuser.visualization.prediction_visualizer import (
            PredictionVisualizer,
        )

        return PredictionVisualizer(
            lead_config=self.lead_config,
            data=data,
            prediction=prediction,
        )

    def visualize_ground_truth(
        self,
        data: TransfuserForwardBatch,
    ) -> GroundTruthVisualizer:
        """Build the visualizer of the ground-truth labels for one sample.

        Args:
            data: Dictionary containing batched input data tensors.

        Returns:
            The ground-truth visualizer.
        """
        # Imported here: the visualization package imports the evaluation
        # policy runner, which imports this module.
        from lead.policy.transfuser.visualization.ground_truth_visualizer import (
            GroundTruthVisualizer,
        )

        return GroundTruthVisualizer(lead_config=self.lead_config, data=data)

    def visualize_features(
        self,
        data: TransfuserForwardBatch,
        prediction: Prediction,
    ) -> FeatureMapVisualizer:
        """Build the visualizer of the label and prediction feature maps for one sample.

        Args:
            data: Dictionary containing batched input data tensors.
            prediction: Model outputs to visualize.

        Returns:
            The feature-map visualizer.
        """
        # Imported here: the visualization package imports the evaluation
        # policy runner, which imports this module.
        from lead.policy.transfuser.visualization.feature_map_visualizer import (
            FeatureMapVisualizer,
        )

        return FeatureMapVisualizer(
            lead_config=self.lead_config,
            data=data,
            prediction=prediction,
        )

    def prepare_for_training(self) -> None:
        """Patch norm layers to run in fp32 and optionally freeze the backbone."""
        if self.config.norm_layers_in_fp32:
            precision.patch_norm_fp32(self)
        self.backbone.requires_grad_(not self.config.freeze_backbone)
        if self.config.freeze_backbone:
            self.backbone.eval()


@dataclass
class Prediction:
    """Raw output predictions from the model."""

    # Planning prediction
    future_waypoints: jt.Float[torch.Tensor, "bs n_waypoints 2"] | None
    target_speed_distribution: jt.Float[torch.Tensor, "bs num_speed_classes"] | None
    target_speed_scalar: jt.Float[torch.Tensor, " bs"] | None
    route: jt.Float[torch.Tensor, "bs n_checkpoints 2"] | None

    # CARLA perception prediction
    semantic: (
        jt.Float[torch.Tensor, "bs num_semantic_classes img_height img_width"] | None
    )
    bev_semantic: (
        jt.Float[torch.Tensor, "bs num_bev_classes bev_height bev_width"] | None
    )
    depth: jt.Float[torch.Tensor, "bs img_height img_width"] | None
    bounding_box: CenterNetBoundingBoxPrediction | None
    radar_features: jt.Float[torch.Tensor, "B Q C"] | None
    radar_predictions: jt.Float[torch.Tensor, "B Q 4"] | None

    # Auxiliary values the heads recorded during the forward pass; compute_loss
    # appends to it and hands it to the trainer for scalar logging.
    auxiliary_log: AuxiliaryLog = field(default_factory=dict)
    planning_losses: TaskLosses = field(default_factory=dict)
    pooled_bev: torch.Tensor | None = None


@dataclass
class AgentPrediction:
    """A prediction extended with the controls the driving agent tracked from it."""

    prediction: Prediction

    # Target speed after the test-time brake threshold and optional lowering.
    target_speed: torch.Tensor | None
    steer: float
    throttle: float
    brake: float
    # Per-modality controls: None when the model did not predict that modality.
    waypoints_steer: float | None
    waypoints_throttle: float | None
    waypoints_brake: float | None
    route_steer: float | None
    target_speed_throttle: float | None
    target_speed_brake: float | None

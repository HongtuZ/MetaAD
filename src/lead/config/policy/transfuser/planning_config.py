"""Planning decoder of the TransFuser model."""

from lead.config.node import ConfigNode, overridable_property


class TransfuserPlanningConfig(ConfigNode):
    """Planning decoder, route, and waypoint prediction."""

    # If true model will use the planning decoder.
    use_planning_decoder: bool = False

    # Select the context-conditioned variant when planning is enabled.
    use_meta_planning_decoder: bool = False
    meta_history_length: int = 8  # completed transitions per context window
    meta_latent_dim: int = 32
    meta_use_scene_context: bool = True
    # Reuse detached BEVs across consecutive batches instead of replaying sensors.
    meta_stream_training: bool = False
    meta_sensor_dim: int = 64  # projected features from the fused backbone BEV
    meta_scene_loss_weight: float = 1.0
    meta_scenario_loss_weight: float = 0.1
    meta_dynamic_loss_weight: float = 1.0
    meta_unicorn_alpha: float = 1.0 / 11.0  # preserves the default FOCAL ratio of 0.1

    @property
    def meta_camera_stride(self) -> int:
        """Match online observations to the cadence of the logged camera rigs."""
        return self._root.expert.data_collection.camera_store_freq

    def meta_camera_ages(self, length: int) -> tuple[int, ...]:
        """Include the last available rig at or before the oldest state."""
        stride = self.meta_camera_stride
        return tuple(range(0, length + stride, stride))

    @overridable_property
    def meta_focal_loss_weight(self) -> float:
        """UNICORN-SS Eq. 16, with support for an explicit weight override."""
        alpha = self.meta_unicorn_alpha
        if not 0.0 <= alpha < 1.0:
            raise ValueError("meta_unicorn_alpha must be in [0, 1)")
        return self.meta_dynamic_loss_weight * alpha / (1.0 - alpha)

    @property
    def driving_history_length(self) -> int:
        """Number of past state-action pairs to read or buffer."""
        if not (self.use_planning_decoder and self.use_meta_planning_decoder):
            return 0
        if self.meta_history_length < 1:
            raise ValueError("meta_history_length must be positive")
        return self.meta_history_length

    @property
    def is_pretraining(self) -> bool:
        """Perception-only phase: the planning head is not trained yet."""
        return not self.use_planning_decoder

    @property
    def needs_planning_targets(self) -> bool:
        """Whether the pipeline builds the planning labels: decoder training or dataset visualization."""
        return (
            self.use_planning_decoder
            or self._root.training.experiment.visualize_dataset
        )

    # Number of BEV cross-attention layers in TransFuser.
    transfuser_num_bev_cross_attention_layers: int = 6
    # Number of attention heads in BEV cross-attention.
    transfuser_num_bev_cross_attention_heads: int = 8
    # Dimension of tokens in the transformer.
    transfuser_token_dim: int = 256
    # If true predict target speed.
    predict_target_speed: bool = True
    # If true predict spatial path.
    predict_spatial_path: bool = True
    # If true predict temporal spatial waypoints.
    predict_temporal_spatial_waypoints: bool = True
    # Carla target speed prediction classes in m/s.
    target_speed_classes: list[float] = [
        0.0,
        4.0,
        8.0,
        10.0,
        13.88888888,
        16.0,
        17.77777777,
        20.0,
    ]
    # If true smooth the route points with a spline.
    smooth_route: bool = True
    # Number of route points we use for smoothing.
    num_route_points_smoothing: int = 20
    # Number of route checkpoints to predict. Needs to be smaller than num_route_points_smoothing!
    num_route_points_prediction: int = 10

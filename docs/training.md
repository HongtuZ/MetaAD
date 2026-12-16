# Training

TransFuser trains in two phases: perception first, then planning on top of the
pretrained weights.

## Build the cache

Cacheable data (lidar raster, planning and detection targets) are
precomputed once, for both normal and perturbated sensor views. The rest will be read directly from the py123d logs:

```console
user@host:~/lead$ bash scripts/common/build_cache.sh
```

Training never builds the cache. Enabling `read_from_cache_store` without a built
store fails at startup.

The store's manifest also carries a `cache_finger_print`: the config values that
decide what a cached tensor holds (BEV geometry, sensor preprocessing, label
knobs). Building or reading a store whose fingerprint no longer matches the
current config fails the same way, instead of silently serving samples built
under a different config — rebuild it with `force_cache_rebuild=true`.

## Training

Perception pre-training

```console
user@host:~/lead$ bash scripts/common/pretrain.sh
```

From the pre-trained checkpoint we enable the planning decoder and start the post-training:

```console
user@host:~/lead$ bash scripts/common/posttrain.sh
```

For training on multiple nodes or GPUs, see the SLURM scripts for [pre-training](../scripts/slurm/pretrain.sh) and [post-training](../scripts/slurm/posttrain.sh).

### Optional MetaPlanningDecoder

The post-training script already sets `policy.transfuser.use_planning_decoder=true`.
To condition its planning queries on the recent driving history, run

```bash
LEAD_CONFIG="policy.transfuser.use_meta_planning_decoder=true" bash scripts/common/posttrain.sh
```

This adapts [UNICORN-SS](https://proceedings.neurips.cc/paper_files/paper/2024/file/8a30aba6514b56d02976f49797f6338a-Paper-Conference.pdf)
to imitation learning without rewards. The encoder reads completed transitions
`(s, a, s_next)`. Actions contain steering, throttle and brake. With scene
context enabled, the default 71-dimensional state combines these observations.

| State component | Dimensions | Input |
| --- | ---: | --- |
| Ego and navigation | 7 | Normalized speed and three target points |
| Scene | 64 | Fused TransFuser BEV, pooled to 2 × 2 and linearly projected |

The task encoder uses the same BEV as the planner. The current capture
uses the existing backbone output. For logged history, the same backbone
processes each past RGB rig and its own motion-aligned LiDAR raster in
evaluation mode without gradients. Context losses train the scene projection
and task encoder. The main losses still follow the backbone freezing setting.

By default, training adds four backbone passes at ages 5, 10, 15 and 20 ticks.
This increases log reads and compute even with cached anchor rasters.
Online inference caches pooled features from previous calls and reads ages
5 and 10, so each tick runs the backbone once. Each capture supplies the
states from that tick until the next capture. Missing captures use zero
features. Only the last state sees the current BEV.

Training reads two consecutive windows per log sample, each spanning
`meta_history_length` transitions (default 8). The encoder averages valid transition
embeddings in each window into a task vector (default 32 dimensions). FOCAL
compares these vectors within each device's batch. Windows from the same log form
positive pairs. Negative pairs require at least two logs. Empty windows are skipped.

To predict the next state at tick `i`, the dynamics decoder takes the current
state and action plus the mean embedding of up to 8 preceding transitions at the
default window length. This excludes the transition being predicted. Training
skips predictions with no prior context.

The UNICORN part of the objective is `L_dynamic + alpha / (1 - alpha) * L_focal`.
Set `policy.transfuser.meta_unicorn_alpha` in [0, 1) to control the ratio
(default 1/11, giving a FOCAL coefficient of 0.1). The
`meta_dynamic_loss_weight` scales this objective. An explicit
`meta_focal_loss_weight` overrides the derived FOCAL weight.

Two additional heads supervise the latest task vector during training.
`loss_meta_scene` uses binary cross-entropy for junction presence and the
expert's vehicle, pedestrian, traffic light and stop sign hazard flags.
`loss_meta_scenario` uses cross-entropy for the currently active CARLA scenario.
Unknown labels and samples without context are ignored. These labels are never
fed to the encoder or required at inference. The relative weights
`meta_scene_loss_weight` and `meta_scenario_loss_weight` default to 1.0 and 0.1.

The planner detaches the latest task vector before projecting it onto every query.
Planning gradients update the projection and planner. Only the context losses
update the encoder. Online inference buffers one window and uses the controls
actually applied. The learned queries stay unchanged until the first transition.

Set `policy.transfuser.meta_use_scene_context=false` for the ego-only
`(s, a, s_next)` ablation or its checkpoints. The input width changes from 17
to 145 when scene context is enabled. Train the new layers before evaluation.
Checkpoints with separate camera and traffic CNNs need a new scene projection
and retraining of the context branch.

### Reusing scene features during MetaPlanningDecoder training

Append these overrides to the usual post-training command, or use the local
script with its existing pretrained weights and raster cache.

```bash
LEAD_CONFIG="policy.transfuser.use_meta_planning_decoder=true policy.transfuser.meta_stream_training=true" bash scripts/common/posttrain.sh
```

Keep `training.data.loader_in_order=true` (the default). This mode shuffles
blocks of 64 captures each epoch and advances each batch row in time. Each
rank keeps its own short history of detached, pooled BEVs. The loader reads
ego states and controls for both windows, with no additional historical
camera or point-cloud reads. Training uses one backbone forward per batch,
and the scene projection still receives gradients from the four Meta losses.
No new on-disk cache is required. Evaluation is unchanged.

This changes the sampling order. A continuous run uses a single sensor view.
At an epoch boundary, log change or missing camera tick, the affected row
starts with zero scene history. With default settings it fills after four
steps. Cached features reflect recent weights, training-mode dropout and
color augmentation. Turn off `meta_stream_training` to replay each sample's
history with the current weights in evaluation mode.

Compare steady-state samples/s and `trainer/average_loading_time` after
compilation. The per-step `meta/stream_continuation` metric reports the
fraction of batch rows continuing from the prior capture. A value near zero
throughout training indicates insufficient consecutive anchors for this mode.

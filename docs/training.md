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
To add a history token to the planning memory, run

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

One planning window contains `meta_history_length=16` completed transitions at
4 Hz. At 20 Hz this spans 80 simulator ticks (4 seconds). Each transition
uses the action at the interval start. Logged replay and online inference sample
at ages 80, 75, ..., 5 and 0 relative to the current tick. The final state has
no action. Short histories use left padding and a validity mask. Inference
buffers the controls actually applied and one pooled BEV per tick.

Each training step independently draws `meta_aux_tasks=4` distinct training
logs per rank. Two normal-view windows per log give eight embeddings,
four unordered positive pairs and 24 negative pairs. The minimum gap from
the first window's last state to the second window's first state is
`meta_aux_gap_steps=4` sample intervals (1 second). Starts are thus at least
5 seconds apart by default. Both windows must be complete. Logs too short
for a pair remain available for planning. Draws depend on the experiment
seed, epoch, rank and batch index. No auxiliary windows are used at inference.

The same MLP encodes each transition. Its mean over valid transitions gives a
32-dimensional task vector. FOCAL compares only the independent clips.
Dynamics reconstruction also uses these clips, with a fresh empty context
for each clip. It predicts the next state from the current state, the action
and the mean embedding of earlier transitions. This yields 15 targets per
full window. Scene and scenario supervision still use the main window.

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

The planner detaches the task vector, projects it to the memory width and
applies LayerNorm. A single new key/value token follows the original memory.
The learned queries are unchanged. With no valid transitions the decoder
masks this token. Planning gradients update the projection and planner.
Only the context objectives update the encoder. The previous query-bias
checkpoints have different semantics and lack the token normalization weights.
Start a new run with compatible backbone weights.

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
rank keeps its own short history of detached, pooled BEVs. The main batch
runs the backbone once. The independent auxiliary batch still needs 8 × 17
sensor captures per rank and step with scene context enabled. The loader
reuses cached LiDAR rasters where available. Auxiliary captures run through
the current backbone in evaluation mode without gradients, in chunks of at
most 16 captures. This adds image decoding, memory use and compute. The
existing raster cache is compatible.

This changes the sampling order. A continuous run uses a single sensor view.
At an epoch boundary, log change or missing camera tick, the affected row
starts with masked scene history. With default settings it fills after 16
steps. Cached features reflect recent weights, training-mode dropout and
color augmentation. Turn off `meta_stream_training` to replay each sample's
history with the current weights in evaluation mode.

Compare steady-state samples/s and `trainer/average_loading_time` after
compilation. The per-step `meta/stream_continuation` metric reports the
fraction of batch rows continuing from the prior capture. A value near zero
throughout training indicates insufficient consecutive anchors for this mode.

### Frozen TransFuser BEV features for MetaPlanning

Run from the repository root with the existing dual-view raster and label
cache available. By default the builder reads the ResNet34 v1.5.0 seed 0
checkpoint at epoch 30. Set \`BEV_WEIGHTS\` and a new \`BEV_ROOT\` together
when changing the source checkpoint. The checkpoint needs its sibling
\`config.yaml\`. Both commands use \`PY123D_DATA_ROOT\` or its value in \`.env\`.

\`\`\`bash
GPU_IDS=3 bash scripts/common/frozen_bev.sh build
GPU_IDS=1,2,3,7 bash scripts/common/frozen_bev.sh train
\`\`\`

The commands are separate. Start training after the builder reports
\`COMPLETE\`. The builder writes each log and view atomically. Running the
same build command after an interruption validates existing shard metadata
and skips completed recordings. A lock prevents concurrent writers to one
directory. The two views store the 512 × 10 × 12 grid and a 2048-element
pooled vector per timestamp in BF16 for this checkpoint. Budget about 294 GB
plus metadata. The builder also exports a backbone-only initialization and
the training dataset checks its parameters and running statistics against
the cache digest. Reserve a separate directory for any limited test build.

The training launcher uses the existing raster cache for supervision and
still reads the original logs for ego states, navigation, controls, radar
and future labels. The main sample uses a single view throughout its history.
Independent auxiliary clips and epoch-end t-SNE use the normal view. Historical
features come directly from timestamps, so streamed backbone replay is off.
The frozen backbone stays in evaluation mode. The training step bypasses
both encoders and their fusion, and runs the frozen top-down pyramid from
the stored grid. The radar, box, BEV semantic, planning and Meta heads train.
Image semantic and depth heads, random RGB augmentation and RGB training
visualization are disabled. Deployment still computes features from sensors.
The launcher keeps BF16 and torch.compile max-autotune, and uses the existing
t-SNE dependencies under \`outputs/local_training/tsne_deps\` or \`TSNE_DEPS\`.

### Complete MetaPlanning posttraining store

After building the two frozen views above, use the following commands from
the repository root. The plain `build_cache.sh` command still builds the
original sensor and label cache. The `posttrain` argument chooses a separate
store and reuses that cache and the frozen backbone outputs.

```bash
BUILD_WORKERS=32 bash scripts/common/build_cache.sh posttrain
GPU_IDS=1,2,3,7 bash scripts/common/frozen_bev.sh posttrain
```

Set `POSTTRAIN_ROOT` for both commands to change the destination. The default
under `PY123D_DATA_ROOT` is `meta_posttrain_resnet34_v150_seed0_0030_4hz16_v1`.
The builder uses CPU workers and reserves a single writer per recording.
It reuses completed recordings after interruption and publishes
`manifest.yaml` only when every recording has both views. Use a fresh
destination after changing the source data, checkpoint or cached fields.
Keep the original logs and intermediate stores for rebuilding.

The complete store uses the standard LMDB layout
`<view>/<log>/` with `<timestamp>/<tensor>` keys. It includes the anchor index,
the backbone initialization and its config, all model inputs, history and
labels for this training configuration. BF16 features are stored as their
uint16 bit patterns. Auxiliary draws fetch only normal-view states, actions,
masks and scene context. Training and t-SNE read the complete store directly.
A missing record or incompatible fingerprint raises an error. The launcher
still uses the configured dataset root for metadata and fingerprint checks.

With `policy.transfuser.posttrain_cache` set, `meta_stream_training=true`
shuffles clips across ranks and interleaves their rows by DataLoader worker.
Each sample retains its own complete history, independent view draw and
separately sampled auxiliary pairs. No hidden state crosses batch boundaries.
Use `policy.transfuser.meta_stream_training=false` for fully random anchors.
Keep `training.data.loader_in_order=true` for clip sampling. On this H100
setup the launcher defaults to Flash and math SDPA after a failure in masked
efficient attention backward. Set `LEAD_SAFE_SDPA=0` to use PyTorch defaults.

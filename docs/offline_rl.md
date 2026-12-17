# Offline waypoint post-training

在 H100x8 项目目录中运行。训练使用统一缓存、指定的初始权重和项目 Python 环境，无需打开原始 123D 日志、旧 LMDB 或奖励 Arrow。

```bash
cd /mnt/data/0/user_workspace/zhouhongtu/lead
# 从已标注的数据和已冻结特征重新打包，支持按路线续建
bash scripts/common/offline_rl.sh build
bash scripts/common/offline_rl.sh verify
# 4 卡总批量 1024，默认训练 30 轮
GPU_IDS=0,1,2,3 BATCH_PER_GPU=256 LEAD_CPU_AFFINITY=1 bash scripts/common/offline_rl.sh train
```

默认缓存为 /mnt/dataset/0/zhouhongtu/lead/123D/meta_posttrain_rl_waypoints_v1，使用 RL_ROOT 覆盖。打包时 POSTTRAIN_ROOT 指向原双视角缓存，REWARD_ROOT 指向奖励目录。数据格式或打包来源变化时请选用新的 RL_ROOT。已有缓存可以直接训练，无需重新打包。每次新训练默认从 /mnt/data/0/user_workspace/zhouhongtu/lead/checkpoints/resnet34_v1.5.0/seed0/model_0030.pth 读取参数，使用缓存中的模型配置建立 MetaPlanningDecoder。加载时核对冻结 backbone 的 SHA-256，并检查规划头和雷达检测器的参数名及形状。原模型未包含的 Meta 模块和 Critic 按随机种子初始化，禁用的深度和图像语义头不参与导出。RL_INIT 或 --initial 可显式指定其他兼容权重。只有 --resume 会恢复历史优化器与训练进度。旧的监督训练命令和缓存保持独立。

每条路线一个无 pickle 的 NumPy 分片，按字段连续保存 normal_view 和 perturbated_view 的 BF16 BEV、池化场景、雷达、自车状态、历史控制、目标点、动作与辅助标签。最后一个锚点只用作下一状态。每对相邻锚点共享一份奖励、分项、边界和几何标志。历史重建只取当前路线内的已完成转移。数组 history_actions[j] 是进入状态 j 的已观测三维控制量，符合原有 task encoder 及在线推理接口。RL 动作为当前视角的 future_waypoints，单位米，8 × 2，覆盖 0.25 至 2 秒。训练步长为 0.25 秒。当前策略及 Critic 的状态不包含未来轨迹或奖励标签。

## 训练目标

- 默认历史 32 步，4 Hz，保留 z 的额外 K/V token、独立辅助轨迹窗口及场景和动力学监督。只训练 MetaPlanningDecoder 和独立的 Critic，雷达检测器冻结，backbone 使用已缓存特征。Critic 状态拼接当前池化场景、7 维自车状态和截断梯度的 z。
- 5 个独立 Q 网络以数据集 waypoint 为动作，拟合同一 TD 目标。LCB 为 Q 均值减去 beta 倍总体标准差。下一状态动作来自目标策略，逐坐标添加标准差 0.2 米、裁剪至 ±0.5 米的高斯噪声。默认 gamma=0.99（每个 4 Hz 转移），beta=1。采用有限缓存区间的回报，terminated 和 truncated 处均停止自举。指定 --bootstrap-truncated 可在截断处从已存储的下一状态自举，真实终止仍然停止。离线标注回报与官方 Driving Score 存在差异。
- 默认先训练 Critic 1000 步，之后每两步更新一次 Actor。Actor 目标为 waypoint MSE 减去归一化 LCB 项，再加权合并路线、目标速度和 Meta 辅助损失。归一化系数为 alpha 除以全局平均绝对 LCB，下限保护为 0.001。默认 alpha=2.5，辅助系数 0.1，目标网络软更新 tau=0.005。Actor 和 Critic 学习率分别为 1e-5 和 3e-4。参考 [TD3+BC 作者实现](https://github.com/sfujim/TD3_BC/blob/main/TD3_BC.py)，这里使用 ensemble LCB 代替双 Q 最小值和单 Q 策略目标。
- 默认开启 torch.compile、BF16 自动混合精度与 torchrun，Critic 使用 FP32。默认 GPU 0,1,2,3。每个进程按 BATCH_PER_GPU 取样，也可传 --batch。--steps 限制每轮批次数，仅用于短测。--warmup、--delay、--heads、--gamma、--beta、--alpha、--aux-weight、--history、--epochs 均可调整。

## GPU Replay Buffer

训练默认启用 `--gpu-replay`，不需要重建统一缓存。每个 rank 有独立的 GPU 环形缓冲区（默认双缓冲）、一块页锁定主机内存和一个 CUDA 传输流。后台线程按路线合并连续区间，拷贝两个视角及有效的历史前缀。相邻转移共用锚点，最后一个状态只作下一状态。GPU 根据索引选择视角，构造状态对和历史窗口，独立的辅助轨迹按原有间隔与完整性约束采样。传输完成事件保护主机内存，消费完成事件保护待复用的显存。每个区间只加载一次进入对应缓冲区，仍需从统一缓存持续补充新数据。

- `--replay-batches 0` 默认按每区最多约 32,768 个转移、可用显存和训练预留量自动选择。每卡 batch 256 时，通常每区 128 个 batch，两区合计约 19.06 GiB 显存，另需约 9.53 GiB 页锁定主机数据及分配器开销。训练、优化器和编译另占显存。
- `--replay-depth 0` 在启动时按各卡剩余显存独立选择 2 至 5 个缓冲区。最多使用当时空闲显存的 75%，并按空闲显存的 60% 预留 6 至 12 GiB 训练空间，且预留量不低于每个 batch 中每条样本 24 MiB。分配每个缓冲区前再次检查余量。遇到其他进程抢占显存时，自动减少缓冲区数量或缩小单区容量。每卡 batch 256 时，5 个标准缓冲区约占 47.65 GiB，仍共用一块页锁定主机内存。显存不足时会减小自动选择的单区容量。启动后不会自动缩容，其他任务可能影响可用显存。传 2 及以上的整数可指定缓冲区数量上限。
- 可用 `--replay-batches 64` 减少显存和首次填充时间。在自动深度模式下该值是上限，显存不足时仍可减小单区容量。固定深度并显式设置单区容量时，超出预算会报错。路线过于零散时自动拆分区间，末尾不足一个缓冲区时保留所有完整 batch。
- `--workers 4` 控制首次读取分片和辅助样本的并发度。映射命中率提高后减少线程开销。使用 `--no-gpu-replay` 可回到原来的多进程 DataLoader。
- 维持原分布式采样器、每轮的样本集合和全局 batch。GPU 路径按连续片段遍历，无需为多个 DataLoader worker 交错排列，因此与旧训练的逐步顺序和随机视角序列可能不同。恢复已有权重时不改变优化器或全局步数。
- `metrics.jsonl` 中的 `replay_blocks` 为 rank 0 本次进程累计使用的缓冲区块数，`replay_wait_s` 为主线程累计等待后台提交拷贝的秒数，含首次填充，不含 CUDA 异步等待。 `gpu_peak_gib` 记录 rank 0 的 PyTorch 张量显存分配峰值。评估速度时对比同一轮内多次换区之间的计时，并单独统计首轮加载、编译和保存。

## CUDA Graph 加速

在现有训练命令后追加 `--cuda-graphs --replay-depth 0`，可保留 `torch.compile` 和原有全局 batch，自动为各卡选择缓冲区数量。仅启用 `--cuda-graphs` 时也默认按剩余显存选择容量。未启用图捕获时默认使用两个缓冲区。

Critic 预热阶段结束后，先实际执行 12 次 Actor 更新，再分别捕获单独更新 Critic 和同时更新 Actor、Critic 的固定形状训练步。优化器使用可捕获的融合实现。查看日志中的 `CUDA graph captured` 与指标中的 `graph_replays` 确认已进入回放。对比同一批量下的整轮耗时及样本吞吐，排除首次编译和捕获，并单独记录轮间等待。显存容量增加主要用于预取，数据已就绪时继续增加容量未必提速。

## 保存与恢复

默认保存在 /mnt/data/0/user_workspace/zhouhongtu/lead/outputs/local_training/td3bc_时间戳，也可通过 RUN_DIR 指定新的目录。每轮保存标准 TransFuser 策略 model_XXXX.pth 与 config.yaml，另存最新 rl_state.pth 用于恢复两套优化器、在线网络、目标网络和全局步数。metrics.jsonl 记录损失与 Q 统计，task_z_tsne 每轮对 10 条轨迹各采 20 个完整历史窗口作图。首次编译时 Critic 和延迟更新的 Actor 会分阶段编译。

恢复时将 RUN_DIR 指向已有目录，沿用相同缓存和参数，加上 --resume 和目标总轮数。下面命令使用已有的 RUN_DIR 环境变量。

```bash
GPU_IDS=0,1,2,3 BATCH_PER_GPU=256 RUN_DIR="${RUN_DIR:?set existing run directory}" bash scripts/common/offline_rl.sh train --resume --epochs 30
```


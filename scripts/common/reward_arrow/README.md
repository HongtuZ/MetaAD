# 123D 奖励与 waypoint 动作标注

在 H100x8 的 LEAD 项目中执行以下命令。只使用 CPU，输出与原始日志、后训练缓存分开。

```bash
cd /mnt/data/0/user_workspace/zhouhongtu/lead
bash scripts/common/annotate_rewards.sh
# 单独校验已有标注
bash scripts/common/annotate_rewards.sh verify
```

入口接受 `raw`、`actions`、`align`、`verify` 或 `all`（默认）。前两步可以独立运行，后两步依赖前序输出。单元测试用 `.venv/bin/python scripts/common/reward_arrow/test_annotation.py`。

- `PY123D_DATA_ROOT` 默认为项目 .env 的数据目录。`POSTTRAIN_ROOT` 默认为该目录中的 `meta_posttrain_resnet34_v150_seed0_0030_4hz16_v1`。以这个缓存的 index.npz 为准，路线名、时间戳和索引不能混用其他版本。
- `REWARD_MAPS` 默认为项目下的 `outputs/reward_inputs/npz-maps`。仅使用可信 NPZ，参考代码需要读取其中的对象数组。提供的 8 张地图从用户的 lead_reward 目录复制。缺少 NPZ 的 Town11、12、13、15 采用 py123d 附带的 CARLA OpenDRIVE 车道几何与 123D 地图的交通灯停止区域入口。两种来源的车道分类、停车道与停止线几何可能不同，详见每条路线的 map_source。
- `REWARD_ROOT` 默认为项目下的 `outputs/rewards/lead_waypoints_v1`。原始标注按路线原子写入，重跑时复用匹配的已有文件。修改代码、日志、地图、LMDB 或权重后，请使用新的输出目录。可用 `REWARD_WEIGHTS` 指定 JSON 文件，覆盖参考实现的顶层默认项。若修改 event_weights，应提供完整子字典。
- `REWARD_WORKERS` 和 `ACTION_WORKERS` 分别控制标注和动作读取并行数，默认 16 和 12。按城市分组并行时，可直接调用 annotate.py 并传入互不重叠的 `--towns` 列表。全部完成后再执行 align、verify。

## 奖励含义

calculate_reward.py 和 read_inputs.py 源自用户提供的 lead_reward。批处理复用地图并加速空间查询。原始奖励在 normal_view 的 20 Hz 日志上计算。对于从第 i 帧到第 i+1 帧的转移，取终点帧发生的事件，按 event_id 在一条路线内去重。第 0 帧没有前一帧，相关事件单独列入原始 Arrow 元数据。

```text
progress_reward = 0.05 * (raw_progress_delta_m - offroad_excluded_m + restored_progress_m)
reward = progress_reward - event_cost - low_speed_cost - missed_bypass_cost
```

偏离车道或逆行时扣除正向进展，必要借道恢复被扣进展的 80%。事件成本为事件系数之和的 5 倍。低速与错过绕行机会的成本使用参考代码的场景条件和时间阈值。完整参数在 summary.json 中。事件由离线日志与地图重建，无法保证与仿真器实时判定完全一致。该加法回报不等于 Bench2Drive 官方 Driving Score。规则可能需要轨迹上下文，不能把奖励诊断字段输入在线策略。

## 文件与训练约定

- `raw/*_rewards.arrow` 保留每对相邻原始帧的奖励、events_json、车道和场景诊断以及全路线累计回报。
- `actions.npy` 的形状为 [缓存锚点数, 2, 8, 2]，按缓存全局索引读取。第二维依次为 normal_view 和 perturbated_view。内容来自对应 LMDB 的 future_waypoints，转换为 float32。每个点为当前视角自车坐标下的 (x, y)，单位米，未来 0.25 至 2 秒，间隔 0.25 秒。它是实际行驶轨迹构成的监督动作，无法还原当时策略内部预测的计划。
- `transitions.arrow` 每条路线对应一个 record batch，顺序为 index.npz 的 names。state_index、next_state_index 指向同一路线相邻的缓存锚点。训练时使用同一视角的状态、下一状态与动作。正常视角读取 action，扰动视角读取 action_perturbated_view，两个视角共享奖励。动作覆盖未来 2 秒，环境步长仍为 0.25 秒。每个 reward 对应 (t, t+0.25s] 内 5 个原始奖励之和，按 γ=1 聚合，累计回报从第一个可用锚点重新计起。
- `routes.jsonl` 逐路线记录索引、地图来源以及锚点覆盖前后的步数和回报。每条路线满足 raw_return ≈ prefix_return + aligned_return + suffix_return。缺少完整未来标签的首尾区间只保留在原始文件中。最后一个可用转移标记 truncated=true，由于缓存边界不代表环境终止，terminated=false。不得跨路线构造下一状态。需要自举时使用保存的 next_state_index，明确区分截断与环境终止。
- `summary.json` 汇总配置、来源、样本和回报。verify 逐批检查索引、时间、回报、边界和两份动作，并从每个 Town 回读一条原始 LMDB 路线。

```python
import pyarrow as pa

path = "/mnt/data/0/user_workspace/zhouhongtu/lead/outputs/rewards/lead_waypoints_v1/transitions.arrow"
with pa.memory_map(path, "r") as source:
    batch = pa.ipc.open_file(source).get_batch(0)
    action = batch.column("action").values.values.to_numpy().reshape(-1, 8, 2)
    reward = batch.column("reward").to_numpy()
    print(action.shape, reward.sum())
```


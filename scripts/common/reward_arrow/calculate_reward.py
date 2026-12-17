import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
import pyarrow as pa
from read_inputs import (
    NpzRoadMap,
    apply_npz_conditions,
    build_conditions,
    classify,
    detect,
    emergency_events,
    filter_tracked_contacts,
    load_route,
    locate_map,
    scenario_timeout_events,
)
OUTSIDE = 'OUTSIDE_ROUTE_LANES_INFRACTION'
MIN_SPEED = 'MIN_SPEED_INFRACTION'
REPLACED = {OUTSIDE, MIN_SPEED, 'YIELD_TO_EMERGENCY_VEHICLE', 'SCENARIO_TIMEOUT'}
DEFAULT_WEIGHTS = {'progress_per_meter': 0.05,
 'event_scale': 5.0,
 'borrow_restore': 0.8,
 'clearance_m': 0.25,
 'borrow_transition_seconds': 2.0,
 'slow_min_seconds': 2.0,
 'slow_speed_ratio': 0.65,
 'low_speed_per_second': 0.2,
 'missed_bypass_per_second': 0.2,
 'missed_bypass_grace_seconds': 2.0,
 'stationary_speed_mps': 0.1,
 'event_weights': {'COLLISION_PEDESTRIAN': 1.0,
                   'COLLISION_VEHICLE': 0.7,
                   'COLLISION_STATIC': 0.6,
                   'TRAFFIC_LIGHT_INFRACTION': 0.4,
                   'STOP_INFRACTION': 0.25,
                   'YIELD_TO_EMERGENCY_VEHICLE': 0.4,
                   'SCENARIO_TIMEOUT': 0.4}}

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def read_weights(path):
    return {**DEFAULT_WEIGHTS, **(read_json(path) if path is not None else {})}

def read_progress(data):
    route = data.get('route_position')
    progress = [float(row['route_position.progress_m']) for row in route]
    remaining = [float(row['route_position.remaining_m']) for row in route]
    totals = [p + r for p, r in zip(progress, remaining)]
    return ([100 * p / total for p, total in zip(progress, totals)], totals[0])

def detect_from_logs(data, npz_path, weights):
    road = NpzRoadMap(npz_path) if isinstance(npz_path, (str, Path)) else npz_path
    evidence = apply_npz_conditions(data, build_conditions(data), road)
    filter_tracked_contacts(data, evidence)
    events, _ = detect(evidence, len(data['times']))
    events = [event for event in events if event['event_type'] not in REPLACED]
    events.extend(emergency_events(data, evidence)[0])
    events.extend(scenario_timeout_events(data)[0])
    lanes = evidence['lane_diagnostics']
    context = classify(data, lanes, road, events, weights, evidence['frames'])
    return (sorted(events, key=lambda event: event['frame']), lanes, context)

def compute_rows(route_id, times, raw_rc, length, events, lanes, context, weights):
    by_frame, seen = (defaultdict(list), set())
    for event in events:
        frame, event_id = (event['frame'], event['event_id'])
        if event_id in seen:
            continue
        seen.add(event_id)
        kind = event['event_type']
        coefficient = weights['event_weights'][kind]
        by_frame[frame].append(dict(event_id=event_id, event_type=kind, coefficient=coefficient))
    cumulative_reward = 0.0
    for i in range(1, len(times)):
        dt = (times[i] - times[i - 1]) / 1000000.0
        delta = (raw_rc[i] - raw_rc[i - 1]) * length / 100
        lane = lanes[i]
        outside = bool(lane.get('outside_recorded_lane'))
        wrong = bool(lane.get('wrong_lane_state_geometry'))
        excluded = max(delta, 0.0) if outside or wrong else 0.0
        context_row = context[i]
        restored = excluded * weights['borrow_restore'] if context_row['borrow_decision'] == 'necessary_borrow' else 0.0
        progress_reward = weights['progress_per_meter'] * (delta - excluded + restored)
        event_cost = weights['event_scale'] * math.fsum((e['coefficient'] for e in by_frame[i]))
        reward = progress_reward - event_cost - context_row['low_speed_cost'] - context_row['missed_bypass_cost']
        cumulative_reward += reward
        yield dict(route_id=route_id, frame=i - 1, next_frame=i, timestamp_us=times[i - 1], next_timestamp_us=times[i], dt_s=dt, raw_progress_delta_m=delta, offroad_excluded_m=excluded, restored_progress_m=restored, outside=outside, wrong_direction=wrong, lane_geometry_available=bool(lane.get('available')), **context_row, progress_reward=progress_reward, event_cost=event_cost, events_json=json.dumps(by_frame[i]), reward=reward, cumulative_reward=cumulative_reward)

def write_rewards(path, rows, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)
    index = table.schema.get_field_index('speed_reference_mps')
    speed_reference = pa.array([row['speed_reference_mps'] for row in rows], type=pa.float64())
    table = table.set_column(index, 'speed_reference_mps', speed_reference)
    table = table.replace_schema_metadata({b'reward_config': json.dumps(metadata).encode('utf-8')})
    with pa.OSFile(str(path), 'wb') as sink:
        with pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)

def main():
    parser = argparse.ArgumentParser(description='从原始 LEAD 日志生成逐步奖励 Arrow')
    parser.add_argument('--route', type=Path, required=True, help='原始路线 Arrow 目录')
    maps = parser.add_mutually_exclusive_group(required=True)
    maps.add_argument('--npz-map', type=Path, help='这条路线的 Bench2Drive NPZ')
    maps.add_argument('--maps-npz-root', type=Path, help='按路线 Town 查找 NPZ 的目录')
    parser.add_argument('--output', type=Path, required=True, help='输出 .arrow 文件')
    parser.add_argument('--weights', type=Path, help='可选 JSON，覆盖代码中的默认系数')
    args = parser.parse_args()
    weights = read_weights(args.weights)
    npz_path = args.npz_map or locate_map(args.route, args.maps_npz_root)
    data = load_route(args.route)
    raw_rc, length = read_progress(data)
    print(f'加载地图和判定违规 {npz_path}', flush=True)
    events, lanes, context = detect_from_logs(data, npz_path, weights)
    rows = list(compute_rows(args.route.name, data['times'], raw_rc, length, events, lanes, context, weights))
    frame_zero = [e['event_id'] for e in events if e['frame'] == 0]
    write_rewards(args.output, rows, dict(weights=weights, source=str(args.route), map=str(npz_path), route_length_m=length, events_at_frame_zero=frame_zero))
    print(json.dumps(dict(route=args.route.name, transitions=len(rows), reward_sum=rows[-1]['cumulative_reward'], events_at_frame_zero=frame_zero, output=str(args.output)), ensure_ascii=False))
if __name__ == '__main__':
    main()

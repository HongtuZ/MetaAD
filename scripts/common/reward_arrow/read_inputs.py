from pathlib import Path
import hashlib
import json
import math
import numpy as np
import msgpack
import pyarrow as pa
import pyarrow.ipc as ipc
import re
from collections import defaultdict
from collections import Counter
from itertools import groupby
REQUIRED = ('sync', 'ego_state_se3', 'custom.driving_meta', 'route_position', 'box_detections_se3')

def read(path):
    with pa.memory_map(str(path), 'r') as source:
        is_file = source.read(6) == b'ARROW1'
        source.seek(0)
        reader = ipc.open_file(source) if is_file else ipc.open_stream(source)
        return reader.read_all()

def normalize(x):
    if isinstance(x, dict):
        return {k.decode() if isinstance(k, bytes) else str(k): normalize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [normalize(v) for v in x]
    return x

def unpack(raw):
    return normalize(msgpack.unpackb(raw, raw=False, strict_map_key=False))

def metadata(table):
    raw = (table.schema.metadata or {}).get(b'metadata')
    return unpack(raw) if raw else {}

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def quat_matrix(q):
    w, x, y, z = q
    n = np.linalg.norm(q)
    w, x, y, z = np.array([w, x, y, z]) / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

def load_route(path):
    path = Path(path)
    sync = read(path / 'sync.arrow').to_pylist()
    times = [row['sync.timestamp_us'] for row in sync]
    data = dict(path=path, times=times, metadata={})
    for key in REQUIRED[1:]:
        table = read(path / (key + '.arrow'))
        rows = table.to_pylist()
        aligned = [rows[row[key]] for row in sync]
        data['metadata'][key] = metadata(table)
        data[key] = [unpack(row[key + '.data']) for row in aligned] if key == 'custom.driving_meta' else aligned
    data['pose'] = [row['ego_state_se3.imu_se3'] for row in data['ego_state_se3']]
    data['speed'] = [float(np.linalg.norm(row['ego_state_se3.dynamic_state_se3'][:3])) for row in data['ego_state_se3']]
    lights = read(path / 'traffic_light_detections.arrow').to_pylist()
    lights_by_time = {row['traffic_light_detections.timestamp_us']: row for row in lights}
    data['traffic_light_detections'] = [lights_by_time.get(t) for t in times]
    return data

def cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

def point_in_polygon(point, polygon):
    x, y = point[:2]
    inside = False
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        if (a[1] > y) != (b[1] > y) and x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]:
            inside = not inside
    return inside

def polyline_zone_entries(points, polygon):
    vec = np.diff(points, axis=0)
    lengths = np.linalg.norm(vec, axis=1)
    arc = np.r_[0.0, np.cumsum(lengths)]
    lo, hi = (polygon[:, :2].min(axis=0), polygon[:, :2].max(axis=0))
    candidates = np.flatnonzero(np.all(np.maximum(points[:-1, :2], points[1:, :2]) >= lo, axis=1) & np.all(np.minimum(points[:-1, :2], points[1:, :2]) <= hi, axis=1))
    hits = []
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        p = points[candidates, :2]
        v = vec[candidates, :2]
        edge = b[:2] - a[:2]
        denominator = cross2(v, edge)
        valid = np.abs(denominator) > 1e-10
        denom = np.where(valid, denominator, 1.0)
        t = cross2(a[:2] - p, edge) / denom
        u = cross2(a[:2] - p, v) / denom
        good = valid & (t >= -1e-08) & (t <= 1 + 1e-08) & (u >= -1e-08) & (u <= 1 + 1e-08)
        hits.extend((arc[candidates[good]] + np.clip(t[good], 0, 1) * lengths[candidates[good]]).tolist())
    stations = sorted(set((round(x, 7) for x in [0.0, float(arc[-1])] + hits)))
    entries = []
    for a, b in zip(stations, stations[1:]):
        if b - a < 1e-06:
            continue
        middle = (a + b) / 2
        pos = np.array([np.interp(middle, arc, points[:, k]) for k in range(3)])
        if point_in_polygon(pos, polygon):
            entries.append(a)
    merged = []
    for s in entries:
        if not merged or s - merged[-1] > 0.05:
            merged.append(s)
    return merged

class NpzRoadMap:
    is_npz = True
    CELL = 30.0

    def __init__(self, path, lane_types_file=None):
        self.path = Path(path)
        self.classifications = {}
        self.classification_provenance = None
        if lane_types_file:
            doc = json.loads(Path(lane_types_file).read_text(encoding='utf-8'))
            pass
            self.classification_provenance = doc['provenance']
            for row in doc['lanes']:
                typ = row['type']
                key = (int(row['road_id']), int(row['lane_id']))
                self.classifications[key] = typ
        with np.load(self.path, allow_pickle=True) as source:
            arr = source['arr']
        self.lanes = []
        self.boundaries = defaultdict(list)
        self.signs = []
        self.deduplicated_centers = 0
        seen = set()
        sign_seen = set()
        self.types = Counter()
        for road_id, road in arr:
            rid = int(road_id)
            for lane_id, records in road.items():
                for rec in records:
                    kind = rec.get('Type')
                    self.types[str(kind)] += 1
                    if kind in ('TrafficLight', 'StopSign'):
                        poly = np.asarray(rec['Points'], float)
                        parent = np.asarray(rec['ParentActor_Location'], float)
                        signature = (rid, kind, poly.tobytes(), parent.tobytes())
                        if signature not in sign_seen:
                            self.signs.append(dict(id=f'npz_{rid}_{kind}_{len(self.signs)}', road_id=rid, type=kind, polygon=poly, parent=parent))
                            sign_seen.add(signature)
                        continue
                    key = (rid, int(lane_id))
                    raw = rec.get('Points', [])
                    if not raw:
                        continue
                    points = np.asarray([p[0] for p in raw], float)
                    if kind != 'Center':
                        self.boundaries[key].append(points)
                        continue
                    rotations = np.asarray([p[1] for p in raw], float)
                    junction = np.asarray([bool(p[2]) for p in raw], bool)
                    signature = (key, hashlib.sha256(points.tobytes() + rotations.tobytes() + junction.tobytes()).digest())
                    if signature in seen:
                        self.deduplicated_centers += 1
                        continue
                    seen.add(signature)
                    keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-07]
                    points, rotations, junction = (points[keep], rotations[keep], junction[keep])
                    if len(points) < 2:
                        continue
                    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
                    self.lanes.append(dict(key=key, points=points, rotations=rotations, junction=junction, arc=arc, topology=rec.get('Topology', []), id=len(self.lanes)))
        del arr
        self.classifications_complete = all((l['key'] in self.classifications for l in self.lanes))
        self.grid = defaultdict(list)
        starts = []
        vectors = []
        owners = []
        stations = []
        lengths = []
        for lane in self.lanes:
            s = np.unique(np.r_[np.arange(0, lane['arc'][-1], 0.5), lane['arc'][-1]])
            p = np.column_stack([np.interp(s, lane['arc'], lane['points'][:, k]) for k in range(3)])
            for j in range(len(s) - 1):
                v = p[j + 1] - p[j]
                if np.linalg.norm(v) < 1e-08:
                    continue
                idx = len(starts)
                starts.append(p[j])
                vectors.append(v)
                owners.append(lane['id'])
                stations.append(s[j])
                lengths.append(s[j + 1] - s[j])
                lo = np.floor(np.minimum(p[j, :2], p[j + 1, :2]) / self.CELL).astype(int)
                hi = np.floor(np.maximum(p[j, :2], p[j + 1, :2]) / self.CELL).astype(int)
                for x in range(lo[0], hi[0] + 1):
                    for y in range(lo[1], hi[1] + 1):
                        self.grid[x, y].append(idx)
        self.starts = np.asarray(starts)
        self.vectors = np.asarray(vectors)
        self.owners = np.asarray(owners)
        self.stations = np.asarray(stations)
        self.lengths = np.asarray(lengths)
        self.norm2 = np.sum(self.vectors ** 2, axis=1)
        self.red_lines, self.red_geometry_failures = self.build_red_lines()

    def width_at(self, lane, position, forward):
        forward = np.array(forward, float)
        forward[:2] /= np.linalg.norm(forward[:2])
        normal = np.array([-forward[1], forward[0]])
        offsets = []
        for border in self.boundaries[lane['key']]:
            v = np.diff(border[:, :2], axis=0)
            a = border[:-1, :2] - position[:2]
            denominator = v @ forward[:2]
            valid = np.abs(denominator) > 1e-09
            fractions = np.divide(-(a @ forward[:2]), denominator, out=np.zeros(len(v)), where=valid)
            valid &= (fractions >= 0) & (fractions <= 1)
            heights = border[:-1, 2] + fractions * np.diff(border[:, 2])
            valid &= np.abs(heights - position[2]) < 1.0
            positions = a[valid] + fractions[valid, None] * v[valid]
            offsets.extend((positions @ normal).tolist())
        left = [x for x in offsets if 0.05 < x < 15]
        right = [-x for x in offsets if -15 < x < -0.05]
        if not left or not right:
            return None
        return float(min(left) + min(right))

    def at(self, lane_id, s, with_width=True):
        lane = self.lanes[lane_id]
        s = float(np.clip(s, 0, lane['arc'][-1]))
        p = np.array([np.interp(s, lane['arc'], lane['points'][:, k]) for k in range(3)])
        j = min(len(lane['points']) - 2, max(0, int(np.searchsorted(lane['arc'], s, side='right') - 1)))
        yaw = math.radians(float(lane['rotations'][j, 2]))
        pitch = math.radians(float(lane['rotations'][j, 1]))
        forward = np.array([math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), math.sin(pitch)])
        return dict(location=p.tolist(), forward=forward.tolist(), yaw_deg=math.degrees(yaw), lane_width=self.width_at(lane, p, forward) if with_width else None, road_id=lane['key'][0], lane_id=lane['key'][1], is_junction=bool(lane['junction'][j]), lane_record_id=lane_id, station=s, lane_type=self.classifications.get(lane['key']), input_source='NPZ_dense_centerline_interpolation_and_recorded_rotation')

    def nearest(self, position, kind=None, with_width=True):
        p = np.asarray(position, float) * np.array([1.0, -1.0, 1.0])
        cell = np.floor(p[:2] / self.CELL).astype(int)
        candidates = set()
        for x in range(cell[0] - 2, cell[0] + 3):
            for y in range(cell[1] - 2, cell[1] + 3):
                candidates.update(self.grid.get((x, y), []))
        ids = np.array(sorted(candidates), int) if candidates else np.arange(len(self.starts))
        if kind is not None:
            ids = np.array([i for i in ids if self.classifications.get(self.lanes[self.owners[i]]['key']) == kind], int)
        if not len(ids):
            return None
        f = np.clip(np.sum((p - self.starts[ids]) * self.vectors[ids], axis=1) / self.norm2[ids], 0, 1)
        q = self.starts[ids] + f[:, None] * self.vectors[ids]
        j = int(np.argmin(np.linalg.norm(q - p, axis=1)))
        k = ids[j]
        return self.at(int(self.owners[k]), self.stations[k] + f[j] * self.lengths[k], with_width)

    def build_red_lines(self):
        lines = []
        failures = []
        for sign in self.signs:
            if sign['type'] != 'TrafficLight':
                continue
            matches = 0
            for lane in self.lanes:
                if lane['key'][0] != sign['road_id']:
                    continue
                poly = sign['polygon']
                pts = lane['points']
                if np.any(pts[:, :2].max(axis=0) < poly[:, :2].min(axis=0)) or np.any(pts[:, :2].min(axis=0) > poly[:, :2].max(axis=0)):
                    continue
                for s in polyline_zone_entries(pts, poly):
                    wp = self.at(lane['id'], s)
                    if abs(wp['location'][2] - float(np.mean(poly[:, 2]))) > 2.0:
                        continue
                    if wp['lane_width'] is None:
                        failures.append(dict(id=sign['id'], reason='missing two-sided boundary width', center=np.mean(poly, axis=0).tolist(), road_id=sign['road_id']))
                        continue
                    yaw = math.radians(wp['yaw_deg'])
                    offset = np.array([-math.sin(yaw), math.cos(yaw), 0.0]) * 0.6 * wp['lane_width']
                    lines.append(dict(id=sign['id'], waypoint=wp, stop_line_left_carla=(np.array(wp['location']) + offset).tolist(), stop_line_right_carla=(np.array(wp['location']) - offset).tolist(), center=np.mean(poly, axis=0).tolist(), parent=sign['parent'].tolist(), geometry_source='NPZ_TrafficLight_polygon_directed_entry', official_waypoint_equivalence_verified=False))
                    matches += 1
            if not matches:
                failures.append(dict(id=sign['id'], reason='no reconstructable controlled lane', center=np.mean(sign['polygon'], axis=0).tolist(), road_id=sign['road_id']))
        return (lines, failures)

    def summary(self):
        return dict(path=str(self.path), format='Bench2Drive NPZ', coordinates='CARLA world LH', usable_lanes=len(self.lanes), deduplicated_center_records=self.deduplicated_centers, traffic_light_regions=sum((s['type'] == 'TrafficLight' for s in self.signs)), stop_sign_regions=sum((s['type'] == 'StopSign' for s in self.signs)), reconstructed_red_lane_lines=len(self.red_lines), red_geometry_failures=self.red_geometry_failures, lane_types_complete=self.classifications_complete, exact_CARLA_get_waypoint=False, original_recording_map_equivalence_verified=False)

def locate_map(route, maps_root):
    town = re.search('Town\\d+(?:HD)?', route.name, re.I).group()
    return Path(maps_root) / f'{town}_HD_map.npz'

def decode_array(value):
    if isinstance(value, dict):
        d = {k.decode() if isinstance(k, bytes) else k: v for k, v in value.items()}
        dtype = np.dtype(d['dtype'])
        shape = tuple((int(x) for x in d['shape']))
        raw = d['data']
        return np.frombuffer(raw, dtype=dtype).reshape(shape).astype(float)
    return np.asarray(value, dtype=float)

def ego_geometry(pose, metadata):
    r = quat_matrix(pose[3:])
    yaw = math.atan2(r[1, 0], r[0, 0])
    offset = metadata.get('center_to_imu_se3')
    length, width, height = [float(metadata[k]) for k in ('length', 'width', 'height')]
    center = np.asarray(pose[:3], float) + r @ np.asarray(offset[:3], float)
    rotation = r @ quat_matrix(offset[3:])
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = center
    return dict(center=center, yaw=yaw, length=length, width=width, height=height, pose_matrix=matrix, reference_point='true_geometric_box_center', coordinate_frame='world_iso8855')
KINDS = ('COLLISION_PEDESTRIAN', 'COLLISION_VEHICLE', 'COLLISION_STATIC', 'TRAFFIC_LIGHT_INFRACTION', 'STOP_INFRACTION', 'YIELD_TO_EMERGENCY_VEHICLE', 'SCENARIO_TIMEOUT', 'MIN_SPEED_INFRACTION', 'OUTSIDE_ROUTE_LANES_INFRACTION')
COLLIDABLE = {0, 1, 2, 5, 6, 7, 8, 9}
TYPE_BY_LABEL = {0: 'vehicle.reconstructed', 1: 'walker.reconstructed', 2: 'vehicle.bicycle.reconstructed', 5: 'static.reconstructed', 6: 'static.prop.car.reconstructed', 7: 'traffic.traffic_light', 8: 'traffic.stop', 9: 'traffic.sign.reconstructed'}
GROUPS = ('collision', 'red_light', 'stop', 'outside', 'min_speed', 'yield', 'timeout')

def lane_curve(meta):
    value = meta.get('route_original')
    if value is None:
        return None
    p = decode_array(value)
    if p.ndim != 2 or p.shape[0] < 2 or p.shape[1] < 2 or (not np.all(np.isfinite(p))):
        return None
    p = p[:, :2]
    keep = np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-06]
    p = p[keep]
    return p if len(p) > 1 else None

def project_curve(point, curve, back_m=30.0):
    point = np.asarray(point, dtype=float)[:2]
    starts = curve[:-1]
    vectors = np.diff(curve, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    fractions = np.sum((point - starts) * vectors, axis=1) / (lengths * lengths)
    lower = np.zeros(len(lengths))
    lower[0] = -back_m / lengths[0]
    fractions = np.minimum(1.0, np.maximum(lower, fractions))
    feet = starts + fractions[:, None] * vectors
    distances = np.linalg.norm(feet - point, axis=1)
    j = int(np.argmin(distances))
    arc = np.r_[0.0, np.cumsum(lengths)]
    return dict(xy=feet[j], forward=vectors[j] / lengths[j], distance=float(distances[j]), s=float(arc[j] + fractions[j] * lengths[j]), curve=curve, arc=arc)

def point_at(curve, s):
    lengths = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    arc = np.r_[0.0, np.cumsum(lengths)]
    j = max(0, min(len(lengths) - 1, int(np.searchsorted(arc, s, side='right') - 1)))
    tangent = (curve[j + 1] - curve[j]) / lengths[j]
    return (curve[j] + (s - arc[j]) * tangent, tangent)

def waypoint(xy, forward, z, meta):
    return dict(location=[float(xy[0]), float(xy[1]), float(z)], forward=[float(forward[0]), float(forward[1]), 0.0], yaw_deg=math.degrees(math.atan2(forward[1], forward[0])), road_id=meta.get('road_id'), lane_id=meta.get('ego_lane_id', meta.get('lane_id')), lane_width=float(meta.get('ego_lane_width') or 0.0), is_junction=bool(meta.get('is_junction', False)))

def overlap_25d(ego, raw):
    # A separating bounding circle rules out distant boxes before SAT.
    if math.hypot(raw[0]-ego['center'][0], raw[1]-ego['center'][1]) > (math.hypot(ego['length'], ego['width']) + math.hypot(raw[7],raw[8]))/2+1e-6:
        return False
    center = np.asarray(raw[:3], float)
    length, width, height = map(float, raw[7:10])
    if min(length, width, height) <= 0:
        return False
    if abs(ego['center'][2] - center[2]) > (ego['height'] + height) / 2:
        return False
    q = quat_matrix(raw[3:7])
    angle = math.atan2(q[1, 0], q[0, 0])

    def axes(yaw):
        return (np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)]))
    a, b = axes(ego['yaw'])
    c, d = axes(angle)
    delta = center[:2] - ego['center'][:2]
    for axis in (a, b, c, d):
        radius = (ego['length'] * abs(a @ axis) + ego['width'] * abs(b @ axis) + length * abs(c @ axis) + width * abs(d @ axis)) / 2
        if abs(delta @ axis) > radius:
            return False
    return True

def reconstructed_route(metadata, spacing=1.0):
    keys = ('polyline_x', 'polyline_y', 'polyline_z')
    if not all((k in metadata for k in keys)):
        return None
    p = np.column_stack([metadata[k] for k in keys]).astype(float)
    if len(p) < 2 or not np.all(np.isfinite(p)):
        return None
    p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-06]]
    if len(p) < 2:
        return None
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    samples = np.r_[np.arange(0.0, arc[-1], spacing), arc[-1]]
    points = np.column_stack([np.interp(samples, arc, p[:, j]) for j in range(3)])
    points[:, 1] *= -1
    vectors = np.vstack([np.diff(points, axis=0), points[-1] - points[-2]])
    vectors /= np.linalg.norm(vectors, axis=1)[:, None]
    return [dict(location=point.tolist(), forward=vector.tolist()) for point, vector in zip(points, vectors)]

def build_native_inputs(data, criterion_route=None):
    frames = []
    construction = {}
    n = len(data['times'])
    ego_meta = data['metadata']['ego_state_se3']
    progress_route = criterion_route or reconstructed_route(data['metadata']['route_position'])
    failures = {group: [] for group in GROUPS}
    source_stats = dict(logical_lights=0, physical_light_fallbacks=0, logical_stops=0, contact_candidates=0)
    for i, (pose, meta, boxes) in enumerate(zip(data['pose'], data['custom.driving_meta'], data['box_detections_se3'])):
        available = {k: False for k in GROUPS}
        f = dict(timestamp_us=data['times'][i], _available=available, collisions=[], red_lights=[], stops=[], stop_waypoints=[], emergency_checks=[], scenario_terminations=[], background_speeds=[], min_speed_terminate=False)
        body = ego_geometry(pose, ego_meta)
        position = body['center'] * np.array([1.0, -1.0, 1.0])
        angle = -body['yaw']
        dynamic = data['ego_state_se3'][i]['ego_state_se3.dynamic_state_se3']
        velocity = (quat_matrix(pose[3:]) @ np.asarray(dynamic[:3]) * np.array([1.0, -1.0, 1.0])).tolist()
        f['ego'] = dict(location=position.tolist(), forward=[math.cos(angle), math.sin(angle), 0.0], yaw_deg=math.degrees(angle), velocity=velocity, speed=data['speed'][i], extent_x=body['length'] / 2)
        row_attrs = meta.get('box_attributes') or {}
        entries = list(zip(boxes['box_detections_se3.track_token'], boxes['box_detections_se3.label'], boxes['box_detections_se3.bounding_box_se3']))
        available['collision'] = True
        for token, label, raw in entries:
            if label not in COLLIDABLE:
                continue
            if overlap_25d(body, raw):
                attrs = row_attrs.get(str(token), {})
                actor_id = attrs.get('actor_id', token)
                if isinstance(actor_id, str) and actor_id.isdigit():
                    actor_id = int(actor_id)
                f['collisions'].append(dict(other_id=actor_id, type_id=attrs.get('type_id') or TYPE_BY_LABEL[label], track_token=str(token), label=int(label), type_inferred='type_id' not in attrs, contact_model='planar_OBB_SAT_and_vertical_overlap', ego_center_iso=body['center'].tolist(), other_center_iso=list(raw[:3])))
                source_stats['contact_candidates'] += 1
        curve = lane_curve(meta)
        if curve is not None and meta.get('road_id') is not None and (meta.get('ego_lane_id', meta.get('lane_id')) is not None) and (float(meta.get('ego_lane_width') or 0) > 0):
            projection = project_curve(position, curve)
            for j in range(9):
                xy, forward = point_at(curve, projection['s'] + 0.5 * j)
                f['stop_waypoints'].append(waypoint(xy, forward, position[2], meta))
            far = position - np.array(f['ego']['forward']) * (f['ego']['extent_x'] + 1)
            tail = project_curve(far, curve)
            f['tail_far_waypoint'] = waypoint(tail['xy'], tail['forward'], position[2], meta)
            available['red_light'] = available['stop'] = True
            lights = {}
            for token, label, raw in entries:
                attrs = row_attrs.get(str(token), {})
                center = (np.asarray(raw[:3]) * np.array([1.0, -1.0, 1.0])).tolist()
                if label == 4:
                    f['stops'].append(dict(id=attrs.get('actor_id', token), center=center, extent=[float(x) / 2 for x in raw[7:10]], geometry_source='logical_STOP_SIGN_box', track_token=str(token)))
                    source_stats['logical_stops'] += 1
                if label not in (3, 7):
                    continue
                road = attrs.get('road_id')
                lane = attrs.get('lane_id')
                if label == 3 and attrs.get('affects_ego') is True:
                    road = meta.get('road_id') if road is None else road
                    lane = meta.get('ego_lane_id', meta.get('lane_id')) if lane is None else lane
                if road is None or lane is None:
                    if np.linalg.norm(np.asarray(center[:2]) - position[:2]) <= 15:
                        available['red_light'] = False
                        failures['red_light'].append(dict(frame=i, reason=f'near light {token} has no reconstructable lane association'))
                    continue
                if (road, lane) != (meta.get('road_id'), meta.get('ego_lane_id', meta.get('lane_id'))):
                    continue
                if 'state' not in attrs:
                    if np.linalg.norm(np.asarray(center[:2]) - position[:2]) <= 15:
                        available['red_light'] = False
                        failures['red_light'].append(dict(frame=i, reason=f'near light {token} has no state'))
                    continue
                projected = project_curve(center, curve)
                line_wp = waypoint(projected['xy'], projected['forward'], position[2], meta)
                actor_id = attrs.get('actor_id', token)
                key = (str(actor_id), road, lane)
                source = 'logical_light_trigger_projected_to_lane' if label == 3 else 'physical_light_marker_longitudinal_projection'
                light = dict(id=actor_id, center=line_wp['location'], state=str(attrs['state']).split('.')[-1].capitalize(), stop_waypoints=[line_wp], geometry_source=source, track_token=str(token), recorded_marker_center_carla=center, projection_lateral_m=projected['distance'])
                if key not in lights or label == 3:
                    lights[key] = light
            f['red_lights'] = list(lights.values())
            for light in lights.values():
                source_stats['logical_lights' if light['geometry_source'].startswith('logical') else 'physical_light_fallbacks'] += 1
        velocities = boxes.get('box_detections_se3.velocity_3d')
        if progress_route and velocities is not None and (len(velocities) == len(entries)):
            available['min_speed'] = True
            for (token, label, raw), v in zip(entries, velocities):
                attrs = row_attrs.get(str(token), {})
                if label in (0, 2) and 'role_name' not in attrs:
                    available['min_speed'] = False
                    failures['min_speed'].append(dict(frame=i, reason=f'vehicle {token} has no role_name; cannot certify background population'))
                if attrs.get('role_name') == 'background' and (str(attrs.get('type_id', '')).startswith('vehicle') or label in (0, 2)):
                    if v is None:
                        available['min_speed'] = False
                        failures['min_speed'].append(dict(frame=i, reason=f'background {token} missing velocity'))
                        continue
                    speed = float(np.linalg.norm(v))
                    f['background_speeds'].append(speed)
            f['min_speed_terminate'] = i == n - 1
        frames.append(f)
    assumptions = {'collision': ['Reconstructed yaw-aligned body center is the criterion actor origin.', 'Planar OBB plus vertical overlap supplies synthetic contact conditions, not sensor callbacks.', 'Missing type_id is inferred from the native label; STATIC_PROP_CAR maps to static.prop.car.'], 'red_light': ["route_original's local tangent represents the affected lane; its first segment is extrapolated backwards at most 30 m.", "If logical label=3 is absent, the lane-associated physical marker's longitudinal projection estimates the stop line and ground trigger center.", 'Tail-far road/lane association is taken from current driving_meta, not a live map query.'], 'stop': ['Logical STOP_SIGN boxes supply trigger centers and half extents; physical stop-sign housings are not substituted.', "Forward map queries are reconstructed as 0.5 m samples along route_original's local lane model."], 'min_speed': ['The recorded background actor set supplies the background population for this offline model.', 'Native route_position metadata polyline is resampled at 1 m for the reference checkpoint cursor.', 'The end of the recording supplies the criterion termination tick; no extra settlement unless cursor progress >95%.']}
    missing = {'outside': 'Missing nearest Driving/Parking lane center/width queries and wrong-direction switch history; lane_type or assigned-route distance is not equivalent.', 'yield': 'Missing criterion-to-emergency-vehicle binding and lifecycle; police models in Accident do not establish this criterion.', 'timeout': 'Missing ScenarioTimeout_<name> blackboard state / equivalent lifecycle facts; elapsed active-scenario time alone is not substituted.'}
    for group in GROUPS:
        count = sum((f['_available'][group] for f in frames))
        construction[group] = dict(available_frames=count, total_frames=n, status='constructed' if count else 'unavailable', assumptions=assumptions.get(group, []), missing=missing.get(group) if not count else None, failures=failures[group][:20])
        if not count and construction[group]['missing'] is None:
            construction[group]['missing'] = 'Required native geometry/metadata unavailable; see failures and method assumptions.'
    return dict(route_id=data['path'].name, input_mode='lead_auto', provenance='native_conditions.py: Arrow fields -> reconstructed conditions -> reference predicates', complete_inputs={}, frames=frames, route_transforms=progress_route, min_speed_checkpoints=4, construction=construction, construction_statistics=source_stats, coordinate_conventions=dict(ego_and_boxes='ISO8855 RH', route_original='CARLA LH', criteria='CARLA LH'), changes_to_rc='none; this route polyline is used only for violation criterion inputs')

def logged_colour(data, i, waypoint, line_position):
    meta = data['custom.driving_meta'][i]
    boxes = data['box_detections_se3'][i]
    attributes = meta.get('box_attributes', {})
    candidates = {}
    for token, label, raw in zip(boxes['box_detections_se3.track_token'], boxes['box_detections_se3.label'], boxes['box_detections_se3.bounding_box_se3']):
        if label not in (3, 7):
            continue
        attrs = attributes.get(str(token), {})
        road, lane = (attrs.get('road_id'), attrs.get('lane_id'))
        if label == 3 and attrs.get('affects_ego') is True:
            road = meta.get('road_id') if road is None else road
            lane = meta.get('ego_lane_id', meta.get('lane_id')) if lane is None else lane
        if (road, lane) != (waypoint['road_id'], waypoint['lane_id']):
            continue
        position = np.asarray(raw[:3]) * np.array([1.0, -1.0, 1.0])
        if np.linalg.norm(position[:2] - np.asarray(line_position)[:2]) > 20:
            continue
        state = str(attrs.get('state', '')).split('.')[-1].capitalize()
        if state not in ('Red', 'Yellow', 'Green'):
            continue
        actor = str(attrs.get('actor_id', token))
        candidates.setdefault(actor, set()).add(state)
    if len(candidates) != 1:
        return (None, dict(reason='missing or ambiguous recorded lamp association', actors=list(candidates)))
    actor, states = next(iter(candidates.items()))
    if len(states) != 1:
        return (None, dict(reason='conflicting recorded signal colours', actor_id=actor))
    return (next(iter(states)), dict(recorded_actor_id=actor, association='original road/lane + recorded light within 20m XY of NPZ line'))

def nearby(road, key, p):
    records = getattr(road, key)
    tree = getattr(road, key + '_tree', None)
    if tree is None:
        return records
    return (records[i] for i in sorted(tree.query_ball_point(p, 15.000001)))

def apply_npz_conditions(data, evidence, road_map, assume_wrong_direction_enabled=False):
    diagnostics = []
    red_candidate_audit = []
    last_wp = None
    last_road = last_lane = None
    wrong = False
    n = len(evidence['frames'])
    red_available = 0
    outside_available = 0
    reasons = Counter()
    matched = 0
    for i, f in enumerate(evidence['frames']):
        if 'ego' not in f:
            diagnostics.append(dict(frame=i, timestamp_us=data['times'][i], available=False, reason='no ego geometry'))
            f['_available']['red_light'] = f['_available']['outside'] = False
            red_candidate_audit.append(dict(frame=i, timestamp_us=data['times'][i], known_candidates=[], unknown_candidates=[dict(reason='no ego geometry')], evaluated=False))
            continue
        ego = f['ego']
        p = np.asarray(ego['location'])
        iso = p * np.array([1.0, -1.0, 1.0])
        meta = data['custom.driving_meta'][i]
        wp = road_map.nearest(iso, kind='Driving' if road_map.classifications_complete else None)
        park = road_map.nearest(iso, kind='Parking') if road_map.classifications_complete else None
        width_source = 'NPZ_two_sided_boundary_intersection'
        if wp is not None and wp['lane_width'] is None:
            if (wp['road_id'], wp['lane_id']) == (meta.get('road_id'), meta.get('ego_lane_id', meta.get('lane_id'))):
                value = meta.get('ego_lane_width')
                if value is not None and math.isfinite(float(value)) and (float(value) > 0):
                    wp = dict(wp, lane_width=float(value))
                    width_source = 'logged_ego_lane_width_for_same_road_lane'
        known_wp = wp is not None and wp['lane_width'] is not None
        near = wp
        if park is not None and wp is not None and (math.dist(p, park['location']) <= math.dist(p, wp['location'])):
            near = park
        outside = math.dist(p, near['location']) > near['lane_width'] / 2 + 0.5 if known_wp and near['lane_width'] is not None else None
        if last_wp is None:
            last_wp = wp
        if wp is not None and last_wp is not None:
            if wp['is_junction']:
                wrong = False
            elif last_road != wp['road_id'] or last_lane != wp['lane_id']:
                if last_wp['is_junction']:
                    angle = (wp['yaw_deg'] - ego['yaw_deg']) % 360
                    wrong = not (angle < 120 or angle > 240)
                elif 150 < (last_wp['yaw_deg'] - wp['yaw_deg']) % 360 < 210:
                    wrong = not wrong
            last_road, last_lane, last_wp = (wp['road_id'], wp['lane_id'], wp)
        switch = f.get('wrong_direction_enabled')
        if switch is None and assume_wrong_direction_enabled:
            switch = True
        alignment = bool(wp and (wp['road_id'], wp['lane_id']) == (meta.get('road_id'), meta.get('ego_lane_id', meta.get('lane_id'))))
        matched += alignment
        f['lane'] = dict(driving=wp, parking=park)
        f['wrong_direction_enabled'] = switch
        if i == 0 and wp:
            evidence['initial_waypoint'] = wp
        f['_available']['outside'] = bool(known_wp and evidence.get('route_transforms') and road_map.classifications_complete and (switch is not None))
        outside_available += f['_available']['outside']
        diagnostics.append(dict(frame=i, timestamp_us=data['times'][i], available=known_wp, road_id=wp['road_id'] if wp else None, lane_id=wp['lane_id'] if wp else None, logged_road_id=meta.get('road_id'), logged_lane_id=meta.get('ego_lane_id', meta.get('lane_id')), map_matches_logged_lane=alignment, distance_to_center_m=math.dist(p, wp['location']) if wp else None, horizontal_distance_to_center_m=float(np.linalg.norm(p[:2] - np.asarray(wp['location'])[:2])) if wp else None, lane_width_m=wp['lane_width'] if wp else None, lane_width_source=width_source, is_junction=wp['is_junction'] if wp else None, outside_recorded_lane=outside, wrong_lane_state_geometry=wrong if wp else None, heading_opposes_lane=np.dot(ego['forward'], wp['forward']) < -0.5 if wp else None, wrong_direction_enabled=switch, wrong_direction_violation=wrong and switch if switch is not None and wp else None, lane_types_verified=road_map.classifications_complete, included_in_official_distance_accumulator=f['_available']['outside']))
        f['red_lights'] = []
        far = p - np.asarray(ego['forward']) * (ego['extent_x'] + 1.0)
        tail = road_map.nearest(far * np.array([1.0, -1.0, 1.0]), with_width=False)
        f['tail_far_waypoint'] = tail
        unknown = []
        if tail is None:
            unknown.append(dict(reason='no tail waypoint'))
        for failure in nearby(road_map,'red_geometry_failures',p):
            if math.dist(p, failure['center']) <= 15:
                unknown.append(dict(id=failure.get('id'), road_id=failure.get('road_id'), reason='nearby_map_geometry_failure'))
                reasons['nearby_map_geometry_failure'] += 1
        if tail:
            for line in nearby(road_map,'red_lines',p):
                stop = line['waypoint']
                if math.dist(p, line['center']) > 15:
                    continue
                if (tail['road_id'], tail['lane_id']) != (stop['road_id'], stop['lane_id']):
                    continue
                if np.dot(ego['forward'], stop['forward']) <= 0:
                    continue
                colour, binding = logged_colour(data, i, stop, stop['location'])
                if colour is None:
                    unknown.append(dict(id=line['id'], road_id=stop['road_id'], lane_id=stop['lane_id'], **binding))
                    reasons[binding['reason']] += 1
                    continue
                f['red_lights'].append(dict(id=line['id'], center=line['center'], state=colour, stop_waypoints=[stop], geometry_source=line['geometry_source'], signal_binding=binding))
        available = bool(f['red_lights']) or (tail is not None and (not unknown))
        f['_available']['red_light'] = available
        red_available += available
        red_candidate_audit.append(dict(frame=i, timestamp_us=data['times'][i], known_candidates=[dict(id=x['id'], state=x['state'], stop_lanes=[[w['road_id'], w['lane_id']] for w in x['stop_waypoints']]) for x in f['red_lights']], unknown_candidates=unknown, evaluated=available))
    if outside_available != n:
        for f in evidence['frames']:
            f['_available']['outside'] = False
        for d in diagnostics:
            d['included_in_official_distance_accumulator'] = False
        outside_available = 0
    evidence['lane_diagnostics'] = diagnostics
    evidence['red_candidate_audit'] = red_candidate_audit
    evidence['npz_geometry_audit'] = dict(map=road_map.summary(), logged_road_lane_matches=matched, total_frames=n, original_map_equivalence_verified=False, geometry_policy='user_accepts_reconstructed_NPZ_geometry_as_reference', logged_lane_mismatch_blocks_geometry=False, red_line_definition='directed entry of dense centreline into saved TrafficLight ground polygon', red_distance_center='saved polygon vertex mean; not certified original trigger centre', stop_rule_unchanged=True, collision_rules_unchanged=True)
    evidence['construction']['red_light'] = dict(available_frames=red_available, total_frames=n, status='constructed' if red_available else 'unavailable', missing='Missing geometry or unique historical light association on some frames' if red_available < n else None, assumptions=['NPZ TrafficLight polygon directed entry reconstructs a line; original export semantics unverified.', 'Original road/lane and <=20m XY light proximity bind logged colours; ambiguous matches are unknown.', 'Each complete candidate is evaluated independently; another unknown candidate never suppresses it.', 'Physical light positions may bind colour, but never define a stop line.', 'The saved polygon inventory and version are assumed applicable; original map parity not verified.'], unavailable_reasons=dict(reasons))
    missing = []
    if not evidence.get('route_transforms'):
        missing.append('original assigned route transforms')
    if not road_map.classifications_complete:
        missing.append('sourced complete Driving/Parking/Other lane types')
    if any((f.get('wrong_direction_enabled') is None for f in evidence['frames'])):
        missing.append('wrong-direction switch history or explicit always-enabled assumption')
    if any((not d['available'] for d in diagnostics)):
        missing.append('two-sided lane width or valid same-lane logged width')
    evidence['construction']['outside'] = dict(available_frames=outside_available, total_frames=n, status='constructed' if outside_available else 'unavailable', missing=', '.join(missing) or None, assumptions=['Geometry-only per-frame diagnostics are saved separately and never substituted for cumulative q.', 'Lane width is reconstructed from boundary crossings; no fixed width is guessed.', 'NPZ dense coordinates approximate CARLA get_waypoint; parking needs explicit classification.', 'Always-enabled wrong direction is an explicit assumption.' if assume_wrong_direction_enabled else 'Missing runtime switch remains unknown.'])
    return evidence

def build_conditions(data, road_map=None, allow_light_marker_estimate=False, assume_wrong_direction_enabled=False, lifecycle=None, red_status_code=None, criterion_route_file=None, accept_driven_route_proxy=False, accept_recorded_background_population=False):
    route_info = {'source': 'unknown', 'usable': False, 'missing': 'HF route_position polyline is the driven ego path, not the assigned route; an assigned-route input or explicit proxy opt-in is required.'}
    criterion_route = None
    if criterion_route_file:
        route_document = json.loads(Path(criterion_route_file).read_text(encoding='utf-8'))
        criterion_route = route_document.get('route_transforms')
        route_info = dict(source='supplied_assigned_route', usable=True, provenance=route_document['provenance'])
    evidence = build_native_inputs(data, criterion_route)
    if criterion_route is None and (not accept_driven_route_proxy):
        evidence['route_transforms'] = None
    elif criterion_route is None:
        route_info = dict(source='EXPLICIT_DRIVEN_PATH_PROXY', usable=bool(evidence.get('route_transforms')), assumption='Actual ego path is used as an approximation; not the original assigned route.')
    evidence['criterion_route_audit'] = route_info
    frames = evidence['frames']
    lifecycle_data = None
    if lifecycle:
        lifecycle_data = json.loads(Path(lifecycle).read_text(encoding='utf-8'))
    missing_light_estimates = 0
    for i, f in enumerate(frames):
        if 'ego' not in f:
            continue
        f['_available']['min_speed'] = bool(f['_available']['min_speed'] and evidence.get('route_transforms') and accept_recorded_background_population)
        if not allow_light_marker_estimate:
            removed = [l for l in f['red_lights'] if l.get('geometry_source', '').startswith('physical')]
            if removed:
                f['red_lights'] = [l for l in f['red_lights'] if l not in removed]
                f['_available']['red_light'] = False
                missing_light_estimates += 1
        boxes = data['box_detections_se3'][i]
        labels = boxes['box_detections_se3.label']
        raw_boxes = boxes['box_detections_se3.bounding_box_se3']
        ego_iso = np.array(f['ego']['location']) * np.array([1.0, -1.0, 1.0])
        missing_stop = any((label == 8 and np.linalg.norm(np.asarray(raw[:3]) - ego_iso) < 10 for label, raw in zip(labels, raw_boxes))) and 4 not in labels
        if missing_stop:
            f['_available']['stop'] = False
        if road_map is not None:
            wp = road_map.nearest(ego_iso)
            f['lane'] = {'driving': wp, 'parking': None}
            if road_map.parking_inside(ego_iso):
                f['lane']['parking'] = dict(wp, location=f['ego']['location'], lane_width=0.0)
            f['wrong_direction_enabled'] = bool(assume_wrong_direction_enabled)
            f['_available']['outside'] = bool(evidence.get('route_transforms'))
            f['stop_waypoints'] = road_map.forward_waypoints(wp)
            f['_available']['stop'] = True
            if i == 0:
                evidence['initial_waypoint'] = wp
            map_stops, map_lights = ([], [])
            tl = data.get('traffic_light_detections', [])
            tl_row = tl[i] if tl else None
            states = {}
            if tl_row and red_status_code is not None:
                states = dict(zip(tl_row['traffic_light_detections.lane_id'], tl_row['traffic_light_detections.status']))
            relevant_missing_light = False
            for zone in road_map.stops:
                outline = zone['outline']
                center_iso = np.mean(outline, axis=0)
                if np.linalg.norm(center_iso - ego_iso) > 30:
                    continue
                center = (center_iso * np.array([1.0, -1.0, 1.0])).tolist()
                extents = np.maximum(np.ptp(outline, axis=0) / 2, 0.01)
                if zone['type'] == 2:
                    map_stops.append(dict(id=f"map_stop_{zone['id']}", center=center, extent=extents.tolist(), geometry_source='map_stop_zone_AABB'))
                if zone['type'] != 1:
                    continue
                affected = [lid for lid in zone['lane_ids'] if lid in road_map.lanes]
                if not affected or any((lid not in states for lid in affected)):
                    if np.linalg.norm(center_iso - ego_iso) <= 15:
                        relevant_missing_light = True
                    continue
                stop_wps = []
                is_red = False
                for lid in affected:
                    lane = road_map.lanes[lid]
                    points = lane['points']
                    j = int(np.argmin(np.linalg.norm(points - center_iso, axis=1)))
                    stop_wps.append(road_map.at_arc(lid, lane['arc'][j]))
                    is_red |= int(states[lid]) == int(red_status_code)
                map_lights.append(dict(id=f"map_light_{zone['id']}", center=center, state='Red' if is_red else 'NotRed', stop_waypoints=stop_wps, geometry_source='map_stop_zone_centerline_projection'))
            if map_stops:
                if not f['stops']:
                    f['stops'] = map_stops
            elif missing_stop:
                f['_available']['stop'] = False
            if map_lights:
                f['red_lights'] = map_lights
                far_carla = np.array(f['ego']['location']) - np.array(f['ego']['forward']) * (f['ego']['extent_x'] + 1.0)
                f['tail_far_waypoint'] = road_map.nearest(far_carla * np.array([1.0, -1.0, 1.0]))
                f['_available']['red_light'] = not relevant_missing_light
        if lifecycle_data is not None:
            item = lifecycle_data['frames'][i]
            for key, group in (('emergency_checks', 'yield'), ('scenario_terminations', 'timeout')):
                if key in item:
                    for record in item[key]:
                        if group == 'timeout':
                            pass
                    f[key] = item[key]
                    f['_available'][group] = True
            if 'wrong_direction_enabled' in item:
                f['wrong_direction_enabled'] = item['wrong_direction_enabled']
            if 'min_speed_terminate' in item:
                f['min_speed_terminate'] = item['min_speed_terminate']
            if item.get('background_population_complete') is True:
                speeds = item.get('background_speeds')
                f['background_speeds'] = speeds
                f['_available']['min_speed'] = bool(evidence.get('route_transforms'))
    if road_map is not None:
        evidence['map'] = road_map.summary()
        evidence['construction']['outside'] = dict(assumptions=['Nearest lane/width/junction reconstructed from py123d geometry, not live OpenDRIVE.', 'Parking interior exempts offroad; original parking centerline/width are unavailable.', 'Map object and lane-group IDs stand in for original CARLA road/lane IDs.', 'Wrong-direction test assumes no runtime switch messages.' if assume_wrong_direction_enabled else 'Only offroad is evaluated; wrong-direction component is UNKNOWN and not penalized by default.'], missing='Runtime AC_SwitchWrongDirectionTest and original OpenDRIVE query semantics are not present.')
        for group in ('red_light', 'stop'):
            evidence['construction'][group]['assumptions'].append('Map stop zones are geometry-derived trigger/line proxies; successor ordering may differ from waypoint.next(.5)[0].')
    if missing_light_estimates:
        evidence['construction']['red_light']['missing'] = 'Physical light marker is not a stop line. Marker projection is disabled unless --allow-light-marker-estimate.'
    if frames and all((f['_available'].get('min_speed', False) for f in frames)) and lifecycle_data:
        evidence['construction']['min_speed']['missing'] = None
        evidence['construction']['min_speed']['assumptions'].append('Complete world background speed census supplied with sourced lifecycle facts.')
    elif not accept_recorded_background_population:
        evidence['construction']['min_speed']['missing'] = 'Official exporter saves vehicle boxes inside bb_save_radius (published config: 96m), whereas the attached criterion uses ALL role_name=background vehicles. Need complete world population speeds, or explicit --accept-recorded-background-population approximation.'
    else:
        evidence['construction']['min_speed']['assumptions'].append('EXPLICIT PROXY: radius-limited recorded vehicle population replaces the whole-world background population.')
    if not evidence.get('route_transforms'):
        for group in ('outside', 'min_speed'):
            evidence['construction'][group]['missing'] = str(evidence['construction'][group].get('missing', '')) + ' ' + route_info.get('missing', 'No usable assigned-route transforms are available.')
    for group in GROUPS:
        count = sum((f['_available'].get(group, False) for f in frames))
        details = evidence['construction'][group]
        details.update(available_frames=count, total_frames=len(frames), status='constructed' if count else 'unavailable')
    evidence['method'] = 'logical reconstruction using supplied atomic-criterion rules; no simulator verification'
    evidence['lifecycle_provenance'] = lifecycle_data.get('provenance') if lifecycle_data else None
    evidence['assume_wrong_direction_enabled'] = assume_wrong_direction_enabled
    return evidence

def sub(a, b):
    return [x - y for x, y in zip(a, b)]

def dot(a, b):
    return sum((x * y for x, y in zip(a, b)))

def dist(a, b):
    return math.dist(a, b)

def plus(a, b):
    return [x + y for x, y in zip(a, b)]

def scale(a, c):
    return [x * c for x in a]

def yaw(wp):
    return float(wp['yaw_deg']) % 360

class RouteCursor:

    def __init__(self, route, window=2, start=0, next_only=False):
        self.route, self.index, self.window = (route, start, window)
        self.next_only = next_only
        self.arc = [0.0]
        for a, b in zip(route, route[1:]):
            self.arc.append(self.arc[-1] + dist(a['location'], b['location']))

    def advance(self, location):
        passed = []
        start = self.index + int(self.next_only)
        for i in range(start, min(self.index + self.window + 1, len(self.route))):
            w = self.route[i]
            if dot(sub(location, w['location']), w['forward']) > 0:
                passed.append((self.index, i))
                self.index = i
        return passed
MISSING = {'COLLISION_PEDESTRIAN': 'sensor.other.collision callbacks with other_actor ID/type; 3D overlap is insufficient', 'COLLISION_VEHICLE': 'sensor.other.collision callbacks with other_actor ID/type; 3D overlap is insufficient', 'COLLISION_STATIC': 'sensor.other.collision callbacks and static type; physical meshes/contact not logged', 'TRAFFIC_LIGHT_INFRACTION': 'complete light inventory, original trigger center, affected stop waypoints and tail-far map query', 'STOP_INFRACTION': 'complete stop trigger inventory and exact map waypoint.next(0.5) query; trigger labels alone insufficient', 'OUTSIDE_ROUTE_LANES_INFRACTION': 'original dense route transforms, Driving/Parking map queries and wrong-direction switch history', 'MIN_SPEED_INFRACTION': 'original dense route, ALL role_name=background world speeds per tick, criterion termination', 'YIELD_TO_EMERGENCY_VEHICLE': 'criterion-to-emergency-actor binding, 3D actor poses and actual criterion termination tick', 'SCENARIO_TIMEOUT': 'ScenarioTimeout_<name> blackboard value at criterion termination; scenario duration alone insufficient'}
CLASS = {'COLLISION_PEDESTRIAN': 'CollisionTest:280', 'COLLISION_VEHICLE': 'CollisionTest:280', 'COLLISION_STATIC': 'CollisionTest:280', 'TRAFFIC_LIGHT_INFRACTION': 'RunningRedLightTest:1632', 'STOP_INFRACTION': 'RunningStopTest:1812', 'OUTSIDE_ROUTE_LANES_INFRACTION': 'OutsideRouteLanesTest:987', 'MIN_SPEED_INFRACTION': 'MinimumSpeedRouteTest:1976', 'YIELD_TO_EMERGENCY_VEHICLE': 'YieldToEmergencyVehicleTest:2110', 'SCENARIO_TIMEOUT': 'ScenarioTimeoutTest:2172'}

def coverage(evidence, n):
    e = evidence or {}
    frames = e.get('frames', [])
    cert = e.get('complete_inputs', {})
    result = {}
    needed = {'collision': ['ego', 'collisions'], 'red_light': ['ego', 'red_lights', 'tail_far_waypoint'], 'stop': ['ego', 'stops', 'stop_waypoints'], 'outside': ['ego', 'lane', 'wrong_direction_enabled'], 'min_speed': ['ego', 'background_speeds'], 'yield': ['ego', 'emergency_checks'], 'timeout': ['scenario_terminations']}
    groups = {k: 'collision' for k in KINDS if k.startswith('COLLISION_')}
    groups.update(TRAFFIC_LIGHT_INFRACTION='red_light', STOP_INFRACTION='stop', OUTSIDE_ROUTE_LANES_INFRACTION='outside', MIN_SPEED_INFRACTION='min_speed', YIELD_TO_EMERGENCY_VEHICLE='yield', SCENARIO_TIMEOUT='timeout')
    for kind in KINDS:
        group = groups[kind]
        if e.get('input_mode') == 'lead_auto':
            details = e.get('construction', {}).get(group, {})
            usable = [i for i, f in enumerate(frames) if f.get('_available', {}).get(group) is True and all((k in f and f[k] is not None for k in needed[group]))]
            if group in ('outside', 'min_speed') and (not e.get('route_transforms')):
                usable = []
            count = len(usable)
            result[kind] = dict(status=('evaluated_lead_reconstruction' if count == n else 'evaluated_lead_reconstruction_partial') if count else 'unknown', official_class=CLASS[kind], scored=bool(count), native_arrow_alone=bool(count), evaluated_frames=count, total_frames=n, missing=details.get('missing') if not count else None, assumptions=details.get('assumptions', []), input_model='lead_auto_reconstruction')
            if e.get('npz_geometry_audit'):
                result[kind]['native_arrow_alone'] = False
                result[kind]['input_model'] = 'lead_plus_npz_geometry_reconstruction'
            continue
        valid = len(frames) == n and cert.get(group) is True and all((all((k in f and f[k] is not None for k in needed[group])) for f in frames))
        if group in ('outside', 'min_speed'):
            valid = valid and bool(e.get('route_transforms'))
        if group == 'min_speed':
            valid = valid and all(('min_speed_terminate' in f for f in frames))
        result[kind] = dict(status='evaluated_from_complete_evidence' if valid else 'unknown', official_class=CLASS[kind], missing=None if valid else MISSING[kind], scored=bool(valid), native_arrow_alone=False)
    return result

def segment_intersects(a, b, c, d):

    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    def between(p, q, r):
        return min(p[0], r[0]) <= q[0] <= max(p[0], r[0]) and min(p[1], r[1]) <= q[1] <= max(p[1], r[1])
    o1, o2, o3, o4 = (orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b))
    if o1 * o2 < 0 and o3 * o4 < 0:
        return True
    return any((v == 0 and between(p, q, r) for v, p, q, r in ((o1, a, c, b), (o2, a, d, b), (o3, c, a, d), (o4, c, b, d))))

def detect(evidence, n):
    cov = coverage(evidence, n)
    if not evidence:
        return ([], cov)
    frames = evidence['frames']
    events = []

    def enabled(k):
        return cov[k]['scored']

    def available(group, frame):
        return evidence.get('input_mode') != 'lead_auto' or frames[frame].get('_available', {}).get(group) is True

    def emit(k, i, key, payload=None):
        events.append(dict(event_id=f'{k}:{key}', event_type=k, frame=i, payload=payload or {}, timestamp_us=frames[i]['timestamp_us'], provenance='reference_logic_on_lead_constructed_inputs' if evidence.get('input_mode') == 'lead_auto' else 'ported_reference_on_supplied_evidence'))
    last_id, last_t, last_p = (None, None, None)
    for i, f in enumerate(frames):
        if not enabled('COLLISION_VEHICLE'):
            break
        if not available('collision', i):
            continue
        ego, t = (f['ego'], f['timestamp_us'] / 1000000.0)
        p = ego['location']
        if last_p is not None and dist(p, last_p) > 5:
            last_p = None
        if last_id is not None and t - last_t > 5:
            last_id = None
        for j, c in enumerate(f['collisions']):
            if last_id == c['other_id'] or (last_p is not None and dist(p, last_p) <= 5) or ego['speed'] < 0.1:
                continue
            last_t, last_p = (t, p)
            if c['other_id'] != 0:
                last_id = c['other_id']
            typ = c['type_id']
            if ('static' in typ or 'traffic' in typ) and 'sidewalk' not in typ:
                k = 'COLLISION_STATIC'
            elif 'vehicle' in typ:
                k = 'COLLISION_VEHICLE'
            elif 'walker' in typ:
                k = 'COLLISION_PEDESTRIAN'
            else:
                continue
            emit(k, i, f'{i}:{j}', c)
    last_light = None
    for i, f in enumerate(frames):
        if not enabled('TRAFFIC_LIGHT_INFRACTION'):
            break
        if not available('red_light', i):
            continue
        ego = f['ego']
        p = ego['location']
        ex = ego['extent_x']
        angle = math.radians(ego['yaw_deg'])
        v = [math.cos(angle), math.sin(angle), 0]
        a, b = (plus(p, scale(v, -0.8 * ex)), plus(p, scale(v, -ex - 1)))
        tw = f['tail_far_waypoint']
        for light in f['red_lights']:
            if last_light and last_light == light['id'] or dist(p, light['center']) > 15 or light['state'] != 'Red':
                continue
            for wp in light['stop_waypoints']:
                if (tw['road_id'], tw['lane_id']) != (wp['road_id'], wp['lane_id']) or dot(ego['forward'], wp['forward']) <= 0:
                    continue
                y = math.radians(wp['yaw_deg'])
                offset = [-0.6 * wp['lane_width'] * math.sin(y), 0.6 * wp['lane_width'] * math.cos(y), 0]
                if segment_intersects(a, b, plus(wp['location'], offset), sub(wp['location'], offset)):
                    emit('TRAFFIC_LIGHT_INFRACTION', i, f"{i}:{light['id']}", {'id': light['id'], 'geometry_source': light.get('geometry_source', 'supplied'), 'tail_close': a, 'tail_far': b, 'stop_line_left': plus(wp['location'], offset), 'stop_line_right': sub(wp['location'], offset), 'light_center': light['center'], 'light_distance_m': dist(p, light['center']), 'state': light['state'], 'tail_lane': [tw['road_id'], tw['lane_id']], 'stop_lane': [wp['road_id'], wp['lane_id']], 'forward_dot': dot(ego['forward'], wp['forward']), 'intersection': True})
                    last_light = light['id']
                    break
    target, stopped, last_failed = (None, False, None)

    def affected(wps, stop):
        if dist(stop['center'], wps[0]['location']) > 4:
            return False
        return any((all((abs(w['location'][j] - stop['center'][j]) < 1.2 * stop['extent'][j] for j in (0, 1))) for w in wps))
    for i, f in enumerate(frames):
        if not enabled('STOP_INFRACTION'):
            break
        if not available('stop', i):
            target, stopped = (None, False)
            continue
        ego, wps = (f['ego'], f['stop_waypoints'])
        if target is None:
            if dot(ego['velocity'], ego['forward']) >= -0.17 and dot(ego['forward'], wps[0]['forward']) >= -0.17:
                target = next((s for s in f['stops'] if affected(wps, s)), None)
            continue
        if not stopped and ego['speed'] < 0.1:
            stopped = True
        if not affected(wps, target):
            if not stopped and last_failed != target['id']:
                emit('STOP_INFRACTION', i, f"{i}:{target['id']}", {'id': target['id'], 'stop_completed': stopped, 'geometry_source': target.get('geometry_source', 'supplied'), 'trigger_center': target['center'], 'trigger_extent': target['extent']})
                last_failed = target['id']
            target, stopped = (None, False)
    if enabled('OUTSIDE_ROUTE_LANES_INFRACTION'):
        cursor = RouteCursor(evidence['route_transforms'], 3, next_only=True)
        last_wp = evidence.get('initial_waypoint', frames[0]['lane']['driving'])
        last_road, last_lane, wrong, total, bad = (None, None, False, 0.0, 0.0)
        for i, f in enumerate(frames):
            if not available('outside', i):
                continue
            p = f['ego']['location']
            wp = f['lane']['driving']
            park = f['lane']['parking']
            near = park if park is not None and dist(p, wp['location']) >= dist(p, park['location']) else wp
            outside = dist(p, near['location']) > near['lane_width'] / 2 + 0.5
            if wp['is_junction']:
                wrong = False
            elif last_road != wp['road_id'] or last_lane != wp['lane_id']:
                if last_wp['is_junction']:
                    angle = (yaw(wp) - f['ego']['yaw_deg']) % 360
                    wrong = not (angle < 120 or angle > 240)
                elif 150 < (yaw(last_wp) - yaw(wp)) % 360 < 210:
                    wrong = not wrong
            last_road, last_lane, last_wp = (wp['road_id'], wp['lane_id'], wp)
            for a, b in cursor.advance(p):
                delta = dist(cursor.route[a]['location'], cursor.route[b]['location'])
                total += delta
                if outside or (f['wrong_direction_enabled'] and wrong):
                    bad += delta
                if bad:
                    emit('OUTSIDE_ROUTE_LANES_INFRACTION', i, 'cumulative', {'distance': bad, 'percentage': 100 * bad / total})
    if enabled('MIN_SPEED_INFRACTION'):
        cursor = RouteCursor(evidence['route_transforms'])
        checkpoint_dist = cursor.arc[-1] / int(evidence.get('min_speed_checkpoints', 4))
        last_dist, ego_sum, bg_sum, points, serial = (0.0, 0.0, 0.0, 0, 0)

        def settle(i):
            nonlocal serial
            pct = round(100 * ego_sum / bg_sum, 2) if points > 0 and bg_sum else 100.0
            if pct < 100:
                emit('MIN_SPEED_INFRACTION', i, str(serial), {'percentage': pct})
            serial += 1
        for i, f in enumerate(frames):
            if not available('min_speed', i):
                continue
            cursor.advance(f['ego']['location'])
            if cursor.arc[cursor.index] - last_dist > checkpoint_dist:
                settle(i)
                last_dist = cursor.arc[cursor.index]
                ego_sum, bg_sum, points = (0.0, 0.0, 0)
            bg = f['background_speeds']
            if bg:
                ego_sum += f['ego']['speed']
                bg_sum += sum(bg) / len(bg)
                points += 1
            if f['min_speed_terminate'] and cursor.arc[cursor.index] / cursor.arc[-1] > 0.95:
                settle(i)
    yield_status = {}
    ended = set()
    for i, f in enumerate(frames):
        if not enabled('YIELD_TO_EMERGENCY_VEHICLE'):
            break
        if not available('yield', i):
            continue
        for c in f['emergency_checks']:
            key = c['criterion_id']
            if c.get('ev_location') is not None and c.get('ev_forward') is not None:
                yield_status[key] = dot(c['ev_forward'], sub(f['ego']['location'], c['ev_location'])) > 0
            if c['terminate'] and key not in ended:
                if yield_status.get(key, False):
                    emit('YIELD_TO_EMERGENCY_VEHICLE', i, str(key))
                ended.add(key)
    for i, f in enumerate(frames):
        if not enabled('SCENARIO_TIMEOUT'):
            break
        if not available('timeout', i):
            continue
        for j, c in enumerate(f['scenario_terminations']):
            if c['timeout_blackboard_value']:
                emit('SCENARIO_TIMEOUT', i, f"{c['criterion_id']}:{i}:{j}", {'name': c['name']})
    return (sorted(events, key=lambda e: e['frame']), cov)
EMERGENCY_TYPES = {'vehicle.dodge.charger_police': 'police', 'vehicle.dodge.charger_police_2020': 'police', 'vehicle.ford.ambulance': 'ambulance', 'vehicle.carlamotors.firetruck': 'firetruck'}

def scenario_timeout_events(data, timeout_seconds=240.0):
    events = []
    segments = []
    current = None
    serial = 0

    def check(i, end_us):
        if current is not None and (not current['timed_out']) and ((end_us - current['start_us']) / 1000000.0 > timeout_seconds):
            current['timed_out'] = True
            events.append(dict(event_id=f"ACTIVE_SCENARIO_TIMEOUT:{current['segment_id']}", event_type='SCENARIO_TIMEOUT', frame=i, timestamp_us=data['times'][i], provenance='user_raw_active_type_segment_timer', payload=dict(name=current['type'], segment_id=current['segment_id'], start_us=current['start_us'], elapsed_seconds=(end_us - current['start_us']) / 1000000.0, timeout_seconds=timeout_seconds)))

    def close(i, end_us, reason):
        nonlocal current
        if current is None:
            return
        check(i, end_us)
        current.update(end_us=end_us, duration_seconds=(end_us - current['start_us']) / 1000000.0, end_reason=reason, timeout_seconds=timeout_seconds)
        segments.append(current)
        current = None
    for i, meta in enumerate(data['custom.driving_meta']):
        now = data['times'][i]
        if 'current_active_scenario_type' not in meta:
            if current is not None:
                close(max(0, i - 1), data['times'][max(0, i - 1)], 'field_missing_unknown_gap')
            continue
        value = meta['current_active_scenario_type']
        active = None if value is None or str(value).strip().lower() in ('none', 'null', '') else str(value)
        if current is not None and active != current['type']:
            close(i, now, 'became_none' if active is None else 'active_type_changed')
        if active is not None:
            if current is None:
                current = dict(segment_id=serial, type=active, start_us=now, timed_out=False, starts_at_first_recorded_frame=i == 0)
                serial += 1
            check(i, now)
    if current is not None:
        close(len(data['times']) - 1, data['times'][-1], 'log_boundary_active')
    return (events, segments)

def emergency_events(data, evidence, yield_window_seconds=10.0, trigger_distance_m=50.0):
    window_us = int(round(yield_window_seconds * 1000000.0))
    targets = {}
    events = []
    rows = []
    for i, (meta, boxes, frame) in enumerate(zip(data['custom.driving_meta'], data['box_detections_se3'], evidence['frames'])):
        now = data['times'][i]
        observed = {}
        if 'ego' in frame:
            ego = frame['ego']
            position = np.array(ego['location'])
            forward = np.array(ego['forward'])
            attributes = meta.get('box_attributes', {})
            for token, label, box in zip(boxes['box_detections_se3.track_token'], boxes['box_detections_se3.label'], boxes['box_detections_se3.bounding_box_se3']):
                key = str(token)
                attrs = attributes.get(key, {})
                typ = attrs.get('type_id')
                if typ is None and key in targets:
                    typ = targets[key]['type_id']
                if typ not in EMERGENCY_TYPES:
                    continue
                other = np.array(box[:3], float) * np.array([1.0, -1.0, 1.0])
                if not np.all(np.isfinite(other)):
                    continue
                longitudinal = float(np.dot(other - position, forward))
                distance = float(np.linalg.norm(other - position))
                observed[key] = (typ, longitudinal, distance)
                if key not in targets and longitudinal < 0 and (distance <= trigger_distance_m):
                    targets[key] = dict(token=key, type_id=typ, category=EMERGENCY_TYPES[typ], acquired_frame=i, acquired_timestamp_us=now, deadline_us=now + window_us, yield_window_seconds=yield_window_seconds, yielded=False, settled=False, trigger_distance_limit_m=trigger_distance_m, trigger_distance_m=distance)
        for key, target in targets.items():
            if target['settled']:
                continue
            observation = observed.get(key)
            if observation is not None:
                typ, longitudinal, distance = observation
                target.update(last_seen_frame=i, last_seen_timestamp_us=now, last_longitudinal_m=longitudinal, last_distance_m=distance)
                rows.append(dict(frame=i, timestamp_us=now, token=key, type_id=typ, category=target['category'], longitudinal_m=longitudinal, distance_m=distance, deadline_us=target['deadline_us'], at_settlement=now >= target['deadline_us']))
            if now < target['deadline_us']:
                continue
            target.update(settled=True, settled_frame=i, settled_timestamp_us=now, elapsed_seconds=(now - target['acquired_timestamp_us']) / 1000000.0)
            if observation is None:
                target['outcome'] = 'unobserved_at_deadline_assumed_no_infraction'
            else:
                target.update(distance_at_deadline_m=observation[2], distance_increased_since_trigger=observation[2] > target['trigger_distance_m'], behind_at_deadline=observation[1] < 0, within_distance_at_deadline=observation[2] <= trigger_distance_m)
            if observation is None:
                continue
            if observation[1] > 0:
                target.update(yielded=True, outcome='yielded_observed_in_front_at_deadline')
            elif observation[1] < 0 and observation[2] <= trigger_distance_m:
                target['outcome'] = 'failed_observed_behind_within_distance_at_deadline'
                events.append(dict(event_id=f'TIMED_EMERGENCY:{key}', event_type='YIELD_TO_EMERGENCY_VEHICLE', frame=i, timestamp_us=now, provenance='user_behind_within_distance_at_trigger_and_deadline', payload=dict(target)))
            elif observation[2] > trigger_distance_m:
                target['outcome'] = 'observed_outside_distance_at_deadline_no_infraction'
            else:
                target['outcome'] = 'observed_alongside_not_behind_at_deadline_no_infraction'
    for target in targets.values():
        if not target['settled']:
            target['outcome'] = 'deadline_beyond_recording_assumed_no_infraction'
    return (events, rows, list(targets.values()))

def filter_tracked_contacts(data, evidence):
    previous = {}
    episodes = {}
    excluded = []
    changes = []
    for i, (boxes, frame) in enumerate(zip(data['box_detections_se3'], evidence['frames'])):
        body = ego_geometry(data['pose'][i], data['metadata']['ego_state_se3'])
        center = body['center']
        forward = body['pose_matrix'][:3, 0]
        left = body['pose_matrix'][:3, 1]
        dt = (data['times'][i] - data['times'][i - 1]) / 1000000.0 if i else 0.0
        ego_v = quat_matrix(data['pose'][i][3:]) @ np.asarray(data['ego_state_se3'][i]['ego_state_se3.dynamic_state_se3'][:3])
        now = {}
        vels = boxes.get('box_detections_se3.velocity_3d')
        for j, (token, label, raw) in enumerate(zip(boxes['box_detections_se3.track_token'], boxes['box_detections_se3.label'], boxes['box_detections_se3.bounding_box_se3'])):
            token = str(token)
            position = np.asarray(raw[:3], float)
            v = None if vels is None else vels[j]
            v = np.asarray(v, float) if v is not None and len(v) == 3 and np.all(np.isfinite(v)) else None
            prev = previous.get(token)
            distance = None if prev is None else float(np.linalg.norm(position - prev['position']))
            allowed = 5.0 if prev is None else max(5.0, (np.linalg.norm(prev['velocity']) if prev['velocity'] is not None else 0.0) * dt + 2.0)
            continuous = prev is not None and distance <= allowed
            now[token] = dict(position=position, velocity=v, label=int(label), raw=raw, continuous=continuous)
            if not continuous:
                changes.append(dict(frame=i, timestamp_us=data['times'][i], track_token=token, change='appeared_or_returned' if prev is None else 'position_jump', distance_m=distance, allowed_distance_m=allowed))
        for token in previous.keys() - now.keys():
            changes.append(dict(frame=i, timestamp_us=data['times'][i], track_token=token, change='disappeared'))
        contacts = frame.get('collisions', [])
        touching = {str(c['track_token']) for c in contacts}
        kept = []
        for token in list(episodes):
            if token not in touching:
                del episodes[token]
        for c in contacts:
            token = str(c['track_token'])
            obj = now.get(token)
            reason = episodes.get(token)
            details = {}
            if token not in episodes:
                if obj is None or not obj['continuous']:
                    reason = 'untracked_contact_at_appearance_or_jump'
                else:
                    rel = obj['position'] - center
                    x = float(rel @ forward)
                    y = float(rel @ left)
                    rotation = quat_matrix(obj['raw'][3:7])
                    half = np.asarray(obj['raw'][7:10]) / 2
                    extent_x = float(np.abs(rotation.T @ forward) @ half)
                    extent_y = float(np.abs(rotation.T @ left) @ half)
                    closing = None if obj['velocity'] is None else float((obj['velocity'] - ego_v) @ forward)
                    prev = previous[token]
                    previous_body = ego_geometry(data['pose'][i - 1], data['metadata']['ego_state_se3'])
                    prev_rel = prev['position'] - previous_body['center']
                    prev_x = float(prev_rel @ previous_body['pose_matrix'][:3, 0])
                    previous_overlap = overlap_25d(previous_body, prev['raw'])
                    contact_front = x + extent_x
                    rear = -body['length'] / 2
                    if obj['label'] == 0 and closing is not None and (closing > 0.1) and (float(ego_v @ forward) >= -0.1) and (prev_x < 0) and (x < 0) and (not previous_overlap) and (abs(y) <= body['width'] / 2) and (abs(contact_front - rear) <= 0.75):
                        reason = 'rear_ended_by_tracked_closing_vehicle'
                    details = dict(longitudinal_m=x, lateral_m=y, closing_speed_mps=closing, previous_overlap=previous_overlap, other_front_to_ego_rear_m=contact_front - rear, other_lateral_extent_m=extent_y)
                episodes[token] = reason or 'eligible'
            if reason and reason != 'eligible':
                excluded.append(dict(frame=i, timestamp_us=data['times'][i], track_token=token, reason=reason, payload=c, details=details))
            else:
                kept.append(c)
        frame['collisions'] = kept
        previous = now
    evidence['collision_exclusions'] = excluded
    evidence['track_changes'] = changes
    return dict(excluded_contact_frames=len(excluded), excluded_tokens=len({x['track_token'] for x in excluded}), policy='continuous previous sync tick; jump tolerance max(5m, previous speed*dt+2m); suppress entire overlap episode', rear_end_policy='tracked vehicle closing from behind; previous no overlap; rear contact within 0.75m; not ego reversing')
REFLECTION = np.array([1.0, -1.0, 1.0])
HAZARDS = ('light_hazard', 'stop_sign_hazard', 'walker_hazard', 'vehicle_hazard')
SAFETY_EVENTS = {'COLLISION_PEDESTRIAN', 'COLLISION_VEHICLE', 'COLLISION_STATIC', 'TRAFFIC_LIGHT_INFRACTION', 'STOP_INFRACTION'}

def frame_runs(frames):
    for _, group in groupby(enumerate(frames), key=lambda item: item[1] - item[0]):
        run = [frame for _, frame in group]
        yield (run[0], run[-1])

def relevant_objects(data, i):
    boxes = data['box_detections_se3'][i]
    velocities = boxes.get('box_detections_se3.velocity_3d')
    for j, (token, label, raw) in enumerate(zip(boxes['box_detections_se3.track_token'], boxes['box_detections_se3.label'], boxes['box_detections_se3.bounding_box_se3'])):
        if int(label) not in COLLIDABLE:
            continue
        vector = None if velocities is None else velocities[j]
        yield (str(token), int(label), np.asarray(raw, float), vector)

def hull_at(meta):
    value = meta.get('scenario_obstacles_convex_hull')
    if value is None:
        return None
    hull = np.asarray(decode_array(value), float)
    if hull.ndim == 2 and hull.shape[0] >= 3 and (hull.shape[1] >= 2) and np.isfinite(hull).all():
        return hull[:, :2]
    return None

def hull_blocks_lane(hull, center, forward, lane_width, ego_width, clearance):
    left = np.array([-forward[1], forward[0]])
    xy = (hull - center) @ np.stack([forward, left]).T
    low, high = (np.min(xy[:, 0]), np.max(xy[:, 0]))
    if low <= 0 or high < low + 0.15 or low > 45:
        return False
    half_lane = lane_width / 2
    for s in np.linspace(low + 0.05, high - 0.05, max(5, math.ceil((high - low) / 0.25))):
        hits = []
        for a, b in zip(xy, np.roll(xy, -1, axis=0)):
            if min(a[0], b[0]) <= s < max(a[0], b[0]):
                hits.append(a[1] + (b[1] - a[1]) * (s - a[0]) / (b[0] - a[0]))
        if len(hits) < 2 or max(hits) <= -half_lane or min(hits) >= half_lane:
            continue
        gap = max(min(hits) + half_lane, half_lane - max(hits), 0.0)
        if gap < ego_width + 2 * clearance:
            return True
    return False

def box_overlaps_hull(body, hull, margin):
    center = body['center'][:2] * REFLECTION[:2]
    forward = np.array([math.cos(body['yaw']), -math.sin(body['yaw'])])
    left = np.array([-forward[1], forward[0]])
    edges = np.roll(hull, -1, axis=0) - hull
    for axis in (forward, left, *np.column_stack((-edges[:, 1], edges[:, 0]))):
        other = (hull - center) @ axis
        radius = abs(forward @ axis) * (body['length'] / 2 + margin) + abs(left @ axis) * (body['width'] / 2 + margin)
        if min(other) > radius or max(other) < -radius:
            return False
    return True

def lane_key(lane):
    return (lane.get('road_id'), lane.get('lane_id'))

def borrow_decision(data, lanes, bodies, objects, unsafe_frames, start, end, cfg):
    meta_rows = data['custom.driving_meta']
    times = data['times']
    clearance = cfg['clearance_m']
    around_us = cfg['borrow_transition_seconds'] * 1000000.0
    if start <= 1 or end + 1 >= len(times):
        return 'illegal_missing_entry_or_return'

    def settled(i):
        lane = lanes[i]
        distance = lane.get('horizontal_distance_to_center_m')
        return lane.get('available') and distance is not None and (distance <= 0.8) and (not lane.get('outside_recorded_lane')) and (not lane.get('wrong_lane_state_geometry')) and (not lane.get('heading_opposes_lane')) and (not lane.get('is_junction'))
    entry = next((i for i in range(start - 1, 0, -1) if times[start] - times[i] <= around_us and settled(i)), None)
    if entry is None:
        return 'illegal_missing_entry_or_return'
    rejoin = next((i for i in range(end + 1, len(times)) if times[i] - times[end] <= around_us and settled(i) and (lane_key(lanes[i]) == lane_key(lanes[entry]))), None)
    if rejoin is None:
        return 'illegal_missing_entry_or_return'
    p0 = bodies[entry]['center'][:2] * REFLECTION[:2]
    p1 = bodies[rejoin]['center'][:2] * REFLECTION[:2]
    meta = meta_rows[entry]
    origin = lane_curve(meta)
    hull = hull_at(meta)
    if origin is None or hull is None or (not meta.get('scenario_obstacles_ids')):
        return 'illegal_no_proven_blockage'
    origin_match = project_curve(p0, origin)
    forward = origin_match['forward']
    if origin_match['distance'] > 1 or lanes[entry].get('lane_width_m') is None or (not hull_blocks_lane(hull, origin_match['xy'], forward, lanes[entry]['lane_width_m'], bodies[entry]['width'], clearance)) or ((p1 - p0) @ forward <= max((hull - p0) @ forward) + bodies[rejoin]['length'] / 2):
        return 'illegal_no_proven_blockage'
    lane_ids = cfg.get('_road_lanes', {}).get(lanes[entry]['road_id'], set())
    if len(lane_ids) != 2 or not any((x > 0 for x in lane_ids)) or (not any((x < 0 for x in lane_ids))):
        return 'illegal_no_proven_need_to_borrow'
    if any((lanes[i].get('outside_recorded_lane') for i in range(start, end + 1))):
        return 'illegal_left_drivable_road'
    for i in range(entry, rejoin + 1):
        body = bodies[i]
        if times[i] - times[i - 1] > 100000 or i in unsafe_frames or any((meta_rows[i].get(k) is not False for k in HAZARDS)) or box_overlaps_hull(body, hull, clearance):
            return 'illegal_observed_conflict_or_unproven_safety'
        buffered = {**body, 'length': body['length'] + 2 * clearance, 'width': body['width'] + 2 * clearance}
        for _, _, raw, _ in objects[i]:
            distance = np.linalg.norm(raw[:2] - body['center'][:2])
            if distance > 15:
                continue
            if not np.isfinite(raw[:10]).all() or min(raw[7:10]) <= 0 or overlap_25d(buffered, raw):
                return 'illegal_observed_conflict_or_unproven_safety'
    return 'necessary_borrow'

def front_reference(data, i, body, objects, legal_borrow, cfg, signals=()):
    meta = data['custom.driving_meta'][i]
    if any((meta.get(k) is True for k in HAZARDS)):
        return (None, 'traffic_control_or_hazard')
    if any((meta.get(k) is not False for k in HAZARDS)):
        return (None, 'no_proven_opportunity')
    if any((meta.get(k) is True for k in ('slower_bad_visibility', 'slower_clutterness'))):
        return (None, 'visibility_or_clutter')
    limit = meta.get('speed_limit')
    if not isinstance(limit, (float, int)) or not math.isfinite(limit) or limit <= 0:
        return (None, 'no_proven_opportunity')
    if legal_borrow:
        plan = meta.get('route')
        curve = lane_curve({'route_original': plan})
    else:
        curve = lane_curve(meta)
    if curve is None:
        return (None, 'no_proven_opportunity')
    center = body['center'] * REFLECTION
    ego_route = project_curve(center[:2], curve, back_m=10.0)
    if ego_route['distance'] > cfg['clearance_m'] + body['width'] / 2:
        return (None, 'no_proven_opportunity')
    forward = ego_route['forward']
    horizon = min(30.0, max(12.0, 3.0 * limit))
    for signal in signals:
        if signal['state'] not in ('Red', 'Yellow'):
            continue
        for stop in signal['stop_waypoints']:
            match = project_curve(stop['location'][:2], curve, back_m=10.0)
            if match['distance'] <= body['width'] and -body['length'] / 2 <= match['s'] - ego_route['s'] <= horizon:
                return (None, 'traffic_control_or_hazard')
    if ego_route['arc'][-1] - ego_route['s'] < horizon - 0.5:
        return (None, 'no_proven_opportunity')
    segments = np.diff(curve, axis=0)
    headings = segments / np.linalg.norm(segments, axis=1)[:, None]
    ahead = (ego_route['arc'][1:] >= ego_route['s']) & (ego_route['arc'][:-1] < ego_route['s'] + horizon)
    if meta.get('is_junction') or np.any(headings[ahead] @ forward < math.cos(math.radians(25))):
        return (None, 'turn_or_junction')
    hull = hull_at(meta)
    if hull is not None and (not legal_borrow):
        offsets = hull - ego_route['xy']
        lateral = offsets @ np.array([-forward[1], forward[0]])
        longitudinal = offsets @ forward
        if max(longitudinal) >= 0 and min(longitudinal) < horizon and (min(lateral) <= body['width'] / 2) and (max(lateral) >= -body['width'] / 2):
            return (None, 'obstacle_ahead')
    leader = None
    for _, label, raw, vector in objects:
        pos = raw[:3] * REFLECTION
        if abs(pos[2] - center[2]) > (raw[9] + body['height']) / 2 or np.linalg.norm(pos[:2] - center[:2]) > horizon + 10:
            continue
        if not np.isfinite(raw[:10]).all() or min(raw[7:10]) <= 0:
            return (None, 'no_proven_opportunity')
        match = project_curve(pos[:2], curve, back_m=10.0)
        axis = (quat_matrix(raw[3:7])[:, 0] * REFLECTION)[:2]
        cos = abs(float(axis @ match['forward']))
        sin = math.sqrt(max(0.0, 1 - cos * cos))
        side_extent = (raw[7] * sin + raw[8] * cos) / 2
        if match['distance'] > body['width'] / 2 + side_extent + cfg['clearance_m']:
            continue
        longitudinal_extent = (raw[7] * cos + raw[8] * sin) / 2
        ds = match['s'] - ego_route['s']
        if ds + longitudinal_extent < 0 or ds - longitudinal_extent > horizon:
            continue
        if label not in (0, 2) or vector is None:
            return (None, 'obstacle_ahead')
        vector = np.asarray(vector, float)
        if vector.shape != (3,) or not np.isfinite(vector).all():
            return (None, 'no_proven_opportunity')
        along = float((vector * REFLECTION)[:2] @ match['forward'])
        gap = ds - longitudinal_extent - body['length'] / 2
        if along <= 0.5 or gap < max(3.0, 1.5 * data['speed'][i]):
            return (None, 'front_traffic_limits_progress')
        if leader is None or gap < leader[0]:
            leader = (gap, along)
    if leader is not None and leader[1] < cfg['slow_speed_ratio'] * limit:
        return (None, 'slow_front_vehicle')
    if leader is not None:
        return (min(limit, leader[1]), 'same_path_vehicle')
    return (limit, 'clear_forward_path')

def bypass_reference(meta, lane, body, objects, road, cfg, signals):
    if any((meta.get(k) is not False for k in HAZARDS)):
        return None
    if any((meta.get(k) is not False for k in ('slower_bad_visibility', 'slower_clutterness'))):
        return None
    road_id, lane_id = lane_key(lane)
    lane_ids = cfg['_road_lanes'].get(road_id, set())
    if lane.get('is_junction') or len(lane_ids) != 2 or (not min(lane_ids) < 0 < max(lane_ids)):
        return None
    horizon = lane_curve({'route_original': meta.get('route')})
    original = lane_curve(meta)
    hull = hull_at(meta)
    speed_limit = meta.get('speed_limit')
    if horizon is None or original is None or hull is None or (not meta.get('scenario_obstacles_ids')) or (not isinstance(speed_limit, (int, float))) or (not 0 < speed_limit < math.inf):
        return None
    center = body['center'] * REFLECTION
    base = project_curve(center[:2], original)
    forward = base['forward']
    width = lane.get('lane_width_m')
    if width is None or not hull_blocks_lane(hull, base['xy'], forward, width, body['width'], cfg['clearance_m']):
        return None
    start = project_curve(center[:2], horizon)
    if start['distance'] > 0.8:
        return None
    arc = start['arc']
    stations = np.arange(max(0.0, start['s']), arc[-1], 0.5)
    samples = np.column_stack([np.interp(stations, arc, horizon[:, k]) for k in range(2)])
    yaw = np.diff(horizon, axis=0)
    sample_indices = np.clip(np.searchsorted(arc, stations, side='right') - 1, 0, len(yaw) - 1)
    passed = max((hull - center[:2]) @ forward) + body['length'] / 2
    previous_other_lane = False
    checked = []
    for station, xy, direction in zip(stations, samples, yaw[sample_indices]):
        if any((signal['state'] in ('Red', 'Yellow') and any((np.linalg.norm(xy - np.asarray(stop['location'][:2])) <= 3.0 for stop in signal['stop_waypoints'])) for signal in signals)):
            return None
        waypoint = road.nearest(np.r_[xy, center[2]] * REFLECTION, with_width=False)
        if waypoint is None or waypoint['road_id'] != road_id or waypoint['is_junction'] or (waypoint['lane_id'] not in lane_ids) or (np.linalg.norm(xy - np.asarray(waypoint['location'][:2])) > width / 2):
            return None
        previous_other_lane |= waypoint['lane_id'] != lane_id
        predicted = {**body, 'center': np.r_[xy, center[2]] * REFLECTION, 'yaw': -math.atan2(direction[1], direction[0])}
        if box_overlaps_hull(predicted, hull, cfg['clearance_m']):
            return None
        checked.append(predicted)
        if previous_other_lane and waypoint['lane_id'] == lane_id and ((xy - center[:2]) @ forward > passed) and (np.linalg.norm(xy - np.asarray(waypoint['location'][:2])) <= 0.8):
            duration = 1.5 + (station - start['s']) / min(3.0, speed_limit / 2)
            positions = np.array([sample['center'] for sample in checked])
            for _, label, raw, velocity in objects:
                if not np.isfinite(raw[:10]).all() or min(raw[7:10]) <= 0:
                    return None
                if abs(raw[2] - body['center'][2]) > (raw[9] + body['height']) / 2:
                    continue
                if np.min(np.linalg.norm(positions[:, :2] - raw[:2], axis=1)) > duration * 25 + 10:
                    continue
                if velocity is None and label in (0, 1, 2):
                    return None
                velocity = np.zeros(3) if velocity is None else np.asarray(velocity, float)
                if velocity.shape != (3,) or not np.isfinite(velocity).all():
                    return None
                displacement = velocity[:2] * (duration + 1.0)
                distance2 = float(displacement @ displacement)
                relative = positions[:, :2] - raw[:2]
                fraction = np.clip(relative @ displacement / distance2, 0, 1) if distance2 else 0.0
                swept = relative - np.asarray(fraction)[..., None] * displacement
                radius = (math.hypot(*raw[7:9]) + math.hypot(body['length'], body['width'])) / 2
                if np.min(np.linalg.norm(swept, axis=1)) <= radius + cfg['clearance_m']:
                    buffered = {**predicted, 'length': body['length'] + 2 * cfg['clearance_m'], 'width': body['width'] + 2 * cfg['clearance_m']}
                    for elapsed in np.arange(0.0, duration + 1.25, 0.25):
                        future = raw.copy()
                        future[:3] += velocity * elapsed
                        if any((overlap_25d({**buffered, 'center': sample['center'], 'yaw': sample['yaw']}, future) for sample in checked)):
                            return None
            return min(3.0, speed_limit / 2)
    return None

def spread_penalty(rows, times, active_frames, grace_seconds, per_second, column, severity=None):
    consecutive = 0
    last = 0
    for frame in active_frames:
        if times[frame] - times[frame - 1] > 75000:
            consecutive = 0
            last = 0
            continue
        consecutive = consecutive + 1 if frame == last + 1 else 1
        last = frame
        billable_steps = min(1.0, max(0.0, consecutive - grace_seconds * 20))
        fraction = 1.0 if severity is None else severity[frame]
        rows[frame][column] = per_second / 20 * billable_steps * fraction

def classify(data, lanes, road_map, events, cfg, frames):
    bodies = [ego_geometry(p, data['metadata']['ego_state_se3']) for p in data['pose']]
    objects = [list(relevant_objects(data, i)) for i in range(len(bodies))]
    road_lanes = {}
    for lane in road_map.lanes:
        road_id, lane_id = lane['key']
        road_lanes.setdefault(road_id, set()).add(lane_id)
    cfg = {**cfg, '_road_lanes': road_lanes}
    unsafe_frames = {e['frame'] for e in events if e['event_type'] in SAFETY_EVENTS}
    bad = [i for i, lane in enumerate(lanes) if lane.get('wrong_lane_state_geometry') or lane.get('outside_recorded_lane')]
    rows = [dict(borrow_decision='normal_lane', slow_decision='no_proven_opportunity', speed_reference_mps=None, can_bypass_now=False, low_speed_cost=0.0, missed_bypass_cost=0.0) for _ in bodies]
    for start, end in frame_runs(bad):
        decision = borrow_decision(data, lanes, bodies, objects, unsafe_frames, start, end, cfg)
        for i in range(start, end + 1):
            rows[i]['borrow_decision'] = decision
    slow, missed_bypass, severity = ([], [], {})
    for i, (body, row) in enumerate(zip(bodies, rows)):
        label = row['borrow_decision']
        if label.startswith('illegal') or not lanes[i].get('available'):
            continue
        signals = frames[i].get('red_lights', ())
        ref, reason = front_reference(data, i, body, objects[i], label == 'necessary_borrow', cfg, signals=signals)
        if i and label != 'necessary_borrow' and (reason == 'obstacle_ahead') and (data['speed'][i] <= cfg['stationary_speed_mps']):
            bypass_speed = bypass_reference(data['custom.driving_meta'][i], lanes[i], body, objects[i], road_map, cfg, signals)
            if bypass_speed is not None:
                missed_bypass.append(i)
                row['can_bypass_now'] = True
                if ref is None:
                    ref, reason = (bypass_speed, 'safe_bypass_path')
        row.update(slow_decision=reason, speed_reference_mps=ref)
        if i and ref is not None and (data['speed'][i] < cfg['slow_speed_ratio'] * ref):
            slow.append(i)
            severity[i] = 1 - max(0.0, data['speed'][i]) / ref
    times = data['times']
    spread_penalty(rows, times, slow, cfg['slow_min_seconds'], cfg['low_speed_per_second'], 'low_speed_cost', severity)
    spread_penalty(rows, times, missed_bypass, cfg['missed_bypass_grace_seconds'], cfg['missed_bypass_per_second'], 'missed_bypass_cost')
    return rows

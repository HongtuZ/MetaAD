"""Map adapters for the LEAD per-tick reward reference."""

import gzip
import math
from pathlib import Path

import msgpack
import numpy as np
import pyarrow as pa
from read_inputs import NpzRoadMap, decode_array, polyline_zone_entries
from scipy.spatial import cKDTree


class IndexedMap(NpzRoadMap):
    """Find the same closest segment without scanning the 5x5 cell neighbourhood."""

    def __init__(self, path):
        super().__init__(path)
        self.tree = cKDTree(self.starts + 0.5 * self.vectors)
        self.radius = float(np.sqrt(self.norm2.max())) * 0.5

    def nearest(self, position, kind=None, with_width=True):
        p = np.asarray(position) * [1.0, -1.0, 1.0]
        distance, _ = self.tree.query(p)
        # Any closer segment must have its midpoint in this ball. Far
        # off-map queries retain the reference's local grid semantics.
        if kind is not None or distance + 2 * self.radius >= 2 * self.CELL:
            return super().nearest(position, kind, with_width)
        ids = np.array(
            sorted(self.tree.query_ball_point(p, distance + self.radius + 1.0e-8))
        )
        v = self.vectors[ids]
        f = np.clip(np.sum((p - self.starts[ids]) * v, axis=1) / self.norm2[ids], 0, 1)
        q = self.starts[ids] + f[:, None] * v
        j = np.argmin(np.linalg.norm(q - p, axis=1))
        k = ids[j]
        return self.at(
            int(self.owners[k]), self.stations[k] + f[j] * self.lengths[k], with_width
        )


def xyz(pt):
    return [pt.x, pt.y, pt.z]


def unpack_points(obj):
    return decode_array(obj) * [1.0, -1.0, 1.0]


class OpenDriveMap:
    """For towns without NPZ use the bundled CARLA OpenDRIVE and 123D stop zones."""

    classifications_complete = False

    def __init__(self, town, arrow):
        import carla
        from py123d.parser.opendrive import opendrive_map_parser

        self.path = (
            Path(opendrive_map_parser.__file__).parent
            / "carla_maps"
            / (town + ".xodr.gz")
        )
        self.road = carla.Map(town, gzip.open(self.path, "rt").read())
        keys = sorted(
            {(w.road_id, w.lane_id) for pair in self.road.get_topology() for w in pair}
        )
        self.lanes = [dict(key=k) for k in keys]
        self.red_lines = []
        self.red_geometry_failures = []
        with pa.memory_map(str(arrow), "r") as f:
            table = pa.ipc.open_file(f).read_all()
            layer = table["map_layer"].to_numpy()
            ids = table["object_id"].to_numpy()
            lanes = {int(ids[i]): int(i) for i in np.flatnonzero(layer == 0)}

            def feature(i):
                return msgpack.unpackb(
                    table["features"][int(i)].as_py(), raw=False, strict_map_key=False
                )

            for i in np.flatnonzero(layer == 7):
                zone = feature(i)
                if zone["stop_zone_type"] != 1:
                    continue
                poly = unpack_points(zone["outline"])
                center = poly[:-1].mean(0).tolist()
                sid = f"arrow_{ids[i]}"
                found = False
                for lid in zone["lane_ids"]:
                    if lid not in lanes:
                        continue
                    points = unpack_points(feature(lanes[lid])["centerline"])
                    stations = polyline_zone_entries(points, poly)
                    if not stations:
                        continue
                    arc = np.r_[
                        0.0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()
                    ]
                    hit = [np.interp(stations[0], arc, v) for v in points.T]
                    w = self.nearest(np.asarray(hit) * [1, -1, 1])
                    if w is None or math.dist(hit, w["location"]) > 2:
                        continue
                    self.red_lines.append(
                        dict(
                            id=sid,
                            waypoint=w,
                            center=center,
                            geometry_source="123D_traffic_light_zone_entry",
                        )
                    )
                    found = True
                if not found:
                    self.red_geometry_failures.append(dict(id=sid, center=center))

    def nearest(self, position, kind=None, with_width=True):
        import carla

        x, y, z = position
        w = self.road.get_waypoint(carla.Location(float(x), float(-y), float(z)))
        if not w:
            return None
        tr = w.transform
        return dict(
            road_id=w.road_id,
            lane_id=w.lane_id,
            forward=xyz(tr.get_forward_vector()),
            location=xyz(tr.location),
            lane_width=w.lane_width if with_width else None,
            is_junction=w.is_junction,
            yaw_deg=tr.rotation.yaw,
            input_source="OpenDRIVE",
        )

    def summary(self):
        return dict(
            path=str(self.path),
            format="CARLA OpenDRIVE + 123D traffic light zones",
            usable_lanes=len(self.lanes),
            reconstructed_red_lane_lines=len(self.red_lines),
            red_geometry_failures=len(self.red_geometry_failures),
        )


def load_map(town, root, data):
    npz = root / f"{town}_HD_map.npz"
    if npz.is_file():
        return IndexedMap(npz)
    return OpenDriveMap(town, data / "maps" / "carla" / f"carla_{town.lower()}.arrow")

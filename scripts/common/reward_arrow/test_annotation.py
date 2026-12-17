"""Deterministic examples for the per-tick labels and cache join."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parent))
from align import align  # noqa: E402
from calculate_reward import compute_rows, read_weights  # noqa: E402


class RewardTest(unittest.TestCase):
    def setUp(self):
        times = np.arange(14) * 50_000
        self.ts = times[[1, 6, 11]]
        lanes = [dict(available=True) for _ in times]
        lanes[2]["outside_recorded_lane"] = True
        lanes[3]["wrong_lane_state_geometry"] = True
        events = [
            dict(event_id="a", event_type="TRAFFIC_LIGHT_INFRACTION", frame=f)
            for f in (6, 7)
        ]
        events.append(dict(event_id="b", event_type="STOP_INFRACTION", frame=7))
        context = [
            dict(
                borrow_decision="necessary_borrow" if i == 2 else "normal_lane",
                can_bypass_now=False,
                low_speed_cost=0.2 if i == 1 else 0.0,
                missed_bypass_cost=0.1 if i == 12 else 0.0,
            )
            for i in range(len(times))
        ]
        weights = read_weights(None)
        rows = list(
            compute_rows(
                "x", times, np.arange(len(times)), 100, events, lanes, context, weights
            )
        )
        self.t = pa.Table.from_pylist(rows).replace_schema_metadata(
            {
                b"reward_config": json.dumps(
                    dict(weights=weights, source="x", map_source="test")
                ).encode()
            }
        )
        self.wp = np.arange(3 * 2 * 8 * 2, dtype=np.float32).reshape(3, 2, 8, 2)

    def join(self):
        return align("x", 0, np.arange(3), self.ts, self.wp, self.t)

    def test_boundaries_and_views(self):
        batch, s, _ = self.join()
        rows = batch.to_pylist()
        self.assertEqual([r["event_count"] for r in rows], [1, 1])
        self.assertAlmostEqual(rows[0]["reward"], (5 - 2 + 0.8) * 0.05 - 2.0)
        self.assertAlmostEqual(rows[1]["reward"], 5 * 0.05 - 1.25)
        self.assertAlmostEqual(s["prefix_return"], -0.15)
        self.assertAlmostEqual(s["suffix_return"], 0.0)
        self.assertAlmostEqual(s["raw_return"], s["aligned_return"] - 0.15)
        self.assertEqual([r["truncated"] for r in rows], [False, True])
        self.assertFalse(any(r["terminated"] for r in rows))
        for i, r in enumerate(rows):
            self.assertEqual(r["next_state_index"], i + 1)
            np.testing.assert_array_equal(r["action"], self.wp[i, 0])
            np.testing.assert_array_equal(r["action_perturbated_view"], self.wp[i, 1])

    def test_missing_tick(self):
        self.ts[1] += 1
        with self.assertRaisesRegex(ValueError, "anchor times"):
            self.join()

    def test_wrong_route(self):
        with self.assertRaisesRegex(ValueError, "route or frame"):
            align("y", 1, np.arange(3), self.ts, self.wp, self.t)

    def test_nan_action(self):
        self.wp[1, 0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "waypoint"):
            self.join()


if __name__ == "__main__":
    unittest.main()

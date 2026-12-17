"""Read back all training transitions and sample the original LMDBs for every town."""

import argparse
import json
from collections import Counter
from pathlib import Path

import actions
import numpy as np
import pyarrow as pa


def check(ok, message):
    if not ok:
        raise ValueError(message)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    root = args.output
    actions.ROOT = args.cache
    names, groups, actions.TIMES = actions.load_index(actions.ROOT)
    x = np.load(root / "actions.npy", mmap_mode="r", allow_pickle=False)
    summ = json.loads((root / "summary.json").read_text())
    check(summ["action"]["cache_id"] == actions.cache_id(args.cache), "wrong cache")
    chosen = {}
    for i, n in enumerate(names):
        chosen.setdefault(n.split("_")[0], i)
    for i in chosen.values():
        ids = groups[i]
        ids, fresh = actions.read_actions((names[i], ids))
        np.testing.assert_array_equal(fresh, x[ids])
    print(
        "Verified original LMDB samples from",
        len(chosen),
        "towns,",
        sum(len(groups[i]) for i in chosen.values()) * 2,
        "actions",
    )
    hist = Counter()
    with (
        pa.memory_map(str(root / "transitions.arrow"), "r") as f,
        (root / "routes.jsonl").open() as routes,
    ):
        r = pa.ipc.open_file(f)
        check(r.num_record_batches == len(names) == summ["routes"], "wrong route count")
        for i, (ids, line) in enumerate(zip(groups, routes, strict=True)):
            b = r.get_batch(i)
            s = json.loads(line)

            def c(k, batch=b):
                return batch.column(k).to_numpy(zero_copy_only=False)

            check(
                s["name"] == names[i]
                and s["record_batch"] == i
                and (c("log_id") == i).all(),
                names[i],
            )
            check(
                np.array_equal(c("state_index"), ids[:-1])
                and np.array_equal(c("next_state_index"), ids[1:]),
                names[i],
            )
            check(
                np.array_equal(c("timestamp_us"), actions.TIMES[ids[:-1]])
                and np.array_equal(c("next_timestamp_us"), actions.TIMES[ids[1:]]),
                names[i],
            )
            check(
                not c("terminated").any()
                and c("truncated").sum() == 1
                and c("truncated")[-1],
                names[i],
            )
            check(
                np.isfinite(c("reward")).all()
                and np.isclose(
                    c("reward").sum() + s["prefix_return"] + s["suffix_return"],
                    s["raw_return"],
                    rtol=1.0e-8,
                    atol=1.0e-7,
                ),
                names[i],
            )
            for j, k in enumerate(("action", "action_perturbated_view")):
                check(
                    np.array_equal(
                        b.column(k).values.values.to_numpy().reshape(-1, 8, 2),
                        x[ids[:-1], j],
                    ),
                    names[i],
                )
            hist["transitions"] += len(b)
            hist["pos"] += int((c("reward") > 0).sum())
            hist["neg"] += int((c("reward") < 0).sum())
            hist["zero"] += int((c("reward") == 0).sum())
    check(
        hist["transitions"] == summ["totals"]["transitions"], "wrong transition count"
    )
    print("VERIFIED", dict(hist))


if __name__ == "__main__":
    main()

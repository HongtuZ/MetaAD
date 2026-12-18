#!/usr/bin/env python3
"""Live dashboard for a parallel evaluation output directory.

Serves the evaluation output over HTTP and renders ``index.html`` on every
request from the current contents of ``routes/`` and ``logs/``, so the page
always reflects the real evaluation progress (done / running / pending).
The rendered page is also written back to ``<output-dir>/index.html``.

Usage:
    .venv/bin/python scripts/common/eval_dashboard.py \
        --output-dir outputs/parallel_evaluation/bench2drive \
        --route-dir src/lead/routes/benchmark_routes/bench2drive --port 8090

    # One-shot regeneration of index.html without starting a server:
    .venv/bin/python scripts/common/eval_dashboard.py --output-dir ... --once
"""

from __future__ import annotations

import argparse
import html
import json
import re
import time
import xml.etree.ElementTree as ET
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

RUNNING_LOG_AGE = 120.0  # seconds since last log write to consider a route running
REFRESH_SECONDS = 10
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def load_route_meta(route_dir: Path) -> dict[str, dict]:
    """Route id -> town / scenario, read from the benchmark route XML files."""
    meta: dict[str, dict] = {}
    for xml_file in sorted(route_dir.glob("*.xml")):
        try:
            route = ET.parse(xml_file).getroot().find("route")
        except ET.ParseError:
            continue
        if route is None:
            continue
        scenario = route.find("scenarios/scenario")
        meta[xml_file.stem] = {
            "town": route.get("town", "?"),
            "scenario": scenario.get("type", "—") if scenario is not None else "—",
        }
    return meta


def head_text(path: Path, nbytes: int = 16384) -> str:
    try:
        with path.open("rb") as fh:
            return fh.read(nbytes).decode("utf-8", errors="replace")
    except OSError:
        return ""


def tail_text(path: Path, nbytes: int = 65536) -> str:
    try:
        with path.open("rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - nbytes))
            return ANSI_RE.sub("", fh.read().decode("utf-8", errors="replace"))
    except OSError:
        return ""


def scan_route(route_id: str, out_dir: Path, now: float) -> dict:
    """Collect the current state of one route from its checkpoint and log."""
    info: dict = {"id": route_id, "status": "pending", "score": None, "completion": None,
                  "endpoint": None, "in_route": None, "collisions": None, "duration": None,
                  "scenario": None, "game_time": None, "ratio": None, "gpu": None}
    route_dir = out_dir / "routes" / route_id
    log_path = out_dir / "logs" / f"{route_id}.log"

    checkpoint = route_dir / "checkpoint_endpoint.json"
    if checkpoint.exists():
        try:
            data = json.loads(checkpoint.read_text(encoding="utf-8"))["_checkpoint"]
            records = data.get("records") or []
            if records:
                record = records[-1]
                scores = record.get("scores", {})
                info["score"] = scores.get("score_composed")
                info["completion"] = scores.get("score_route")
                info["status"] = "done"
                info["scenario"] = re.sub(r"_\d+$", "", record.get("scenario_name", "")) or None
                infractions = record.get("infractions", {})
                info["collisions"] = sum(
                    len(infractions.get(key, []))
                    for key in ("collisions_layout", "collisions_pedestrian", "collisions_vehicle")
                )
                info["duration"] = record.get("meta", {}).get("duration_game")
                if info["completion"] is not None:
                    info["endpoint"] = info["completion"] >= 99.99
            else:
                info["status"] = "running"
        except (OSError, ValueError, KeyError):
            info["status"] = "running"

    if log_path.exists():
        age = now - log_path.stat().st_mtime
        tail = tail_text(log_path)
        if info["status"] != "done":
            info["status"] = "running" if age < RUNNING_LOG_AGE else "stalled"
        results = re.findall(r"Results of RouteScenario_\S+ \(repetition \d+\) -+ (\w+)", tail)
        if results and info["endpoint"] is None:
            info["endpoint"] = results[-1] == "SUCCESS"
        in_route = re.findall(r"InRouteTest\s*│\s*(\w+)", tail)
        if in_route:
            info["in_route"] = in_route[-1] == "SUCCESS"
        if info["status"] == "running":
            ticks = re.findall(r"Game time = ([\d.]+) -- Ratio = ([\d.]+)x", tail)
            if ticks:
                info["game_time"], info["ratio"] = float(ticks[-1][0]), float(ticks[-1][1])
        gpu = re.search(r"--gpu (\d+)", head_text(log_path))
        if gpu:
            info["gpu"] = gpu.group(1)
        else:
            port = re.search(r"--port (\d+)", head_text(log_path))
            if port and (int(port.group(1)) - 2000) % 3 == 0:
                info["gpu"] = str((int(port.group(1)) - 2000) // 3)
    return info


def collect_state(out_dir: Path, route_meta: dict[str, dict]) -> dict:
    now = time.time()
    routes = []
    for route_id, meta in route_meta.items():
        info = scan_route(route_id, out_dir, now)
        info["town"] = meta["town"]
        if not info["scenario"]:
            info["scenario"] = meta["scenario"]
        routes.append(info)
    # Also pick up result directories that are not in the route XML set.
    known = set(route_meta)
    for route_dir in sorted((out_dir / "routes").iterdir()) if (out_dir / "routes").exists() else []:
        if route_dir.is_dir() and route_dir.name not in known:
            info = scan_route(route_dir.name, out_dir, now)
            info["town"], info["scenario"] = "?", info["scenario"] or "—"
            routes.append(info)
    routes.sort(key=lambda r: int(r["id"]) if r["id"].isdigit() else 0)
    done = [r for r in routes if r["status"] == "done" and r["score"] is not None]
    return {
        "routes": routes,
        "total": len(routes),
        "done": len(done),
        "running": [r for r in routes if r["status"] == "running"],
        "stalled": [r for r in routes if r["status"] == "stalled"],
        "pending": sum(1 for r in routes if r["status"] == "pending"),
        "mean_score": sum(r["score"] for r in done) / len(done) if done else None,
        "mean_completion": sum(r["completion"] or 0 for r in done) / len(done) if done else None,
        "endpoint_ok": sum(1 for r in done if r["endpoint"]),
    }


def detect_title(out_dir: Path) -> str:
    """Infer benchmark / checkpoint names from the newest evaluation log."""
    logs = sorted((out_dir / "logs").glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True) \
        if (out_dir / "logs").exists() else []
    for log_path in logs[:5]:
        command = re.search(r"--agent-config (\S+)", head_text(log_path))
        if command:
            parts = Path(command.group(1)).parts
            return " / ".join(parts[-3:]).upper()
    return out_dir.name.upper()


def fmt(value, suffix: str = "", digits: int = 2) -> str:
    return "—" if value is None else f"{value:.{digits}f}{suffix}"


def check_cell(value) -> str:
    if value is None:
        return '<td class="muted">—</td>'
    return '<td class="ok">通过</td>' if value else '<td class="bad">失败</td>'


def render_html(state: dict, title: str) -> str:
    total, done = state["total"], state["done"]
    running = state["running"]
    current = "、".join(
        f"{r['id']} (GPU {r['gpu'] or '?'}, {fmt(r['game_time'], 's', 1)})" for r in running
    ) or "—"
    rows = []
    for r in sorted(state["routes"], key=lambda r: (r["status"] != "running",
                                                    int(r["id"]) if r["id"].isdigit() else 0)):
        rid = r["id"]
        demo = f"routes/{rid}/{rid}_demo.mp4"
        log = f"logs/{rid}.log"
        if r["status"] == "done":
            status = '<td class="ok">完成</td>'
            score = f"<td>{fmt(r['score'])}</td><td>{fmt(r['completion'], '%')}</td>"
            checks = check_cell(r["endpoint"]) + check_cell(r["in_route"])
            collisions = f"<td>{r['collisions'] if r['collisions'] is not None else '—'}</td>"
            demo_cell = (f'<td><a href="{demo}" target="_blank">播放 {fmt(r["duration"], "s", 1)}</a></td>'
                         if r["duration"] is not None else f'<td><a href="{demo}" target="_blank">播放</a></td>')
        elif r["status"] == "running":
            status = '<td class="run">运行中</td>'
            score = f'<td colspan="2" class="muted">游戏时间 {fmt(r["game_time"], "s", 1)} · {fmt(r["ratio"], "x", 3)}</td>'
            checks = '<td class="muted">—</td><td class="muted">—</td><td class="muted">—</td>'
            collisions = ""
            demo_cell = f'<td><a href="{demo}" target="_blank">录制中</a></td>'
        elif r["status"] == "stalled":
            status = '<td class="bad">中断</td>'
            score = '<td colspan="2" class="muted">—</td>'
            checks = '<td class="muted">—</td><td class="muted">—</td><td class="muted">—</td>'
            collisions = ""
            demo_cell = f'<td><a href="{log}" target="_blank">日志</a></td>'
        else:
            status = '<td class="muted">等待</td>'
            score = '<td colspan="2" class="muted">—</td>'
            checks = '<td class="muted">—</td><td class="muted">—</td><td class="muted">—</td>'
            collisions = ""
            demo_cell = '<td class="muted">—</td>'
        row_class = ' class="running"' if r["status"] == "running" else ""
        status_rank = {"running": 0, "done": 1, "stalled": 2, "pending": 3}[r["status"]]
        attrs = {
            "id": int(rid) if rid.isdigit() else rid,
            "town": r["town"],
            "scenario": r["scenario"] or "",
            "status": status_rank,
            "score": r["score"],
            "completion": r["completion"],
            "endpoint": None if r["endpoint"] is None else int(r["endpoint"]),
            "inroute": None if r["in_route"] is None else int(r["in_route"]),
            "collisions": r["collisions"],
        }
        data_attrs = "".join(
            f' data-{key}="{html.escape(str(value), quote=True)}"'
            for key, value in attrs.items() if value is not None
        )
        rows.append(
            f'<tr{row_class}{data_attrs}><td>{rid}</td><td>{html.escape(r["town"])}</td>'
            f'<td>{html.escape(r["scenario"] or "—")}</td>{status}{score}{checks}{collisions}'
            f'{demo_cell}<td><a href="routes/{rid}/checkpoint_endpoint.json">JSON</a> · '
            f'<a href="{log}">日志</a></td></tr>'
        )
    mean_score = fmt(state["mean_score"], digits=3)
    mean_completion = fmt(state["mean_completion"], "%", 3)
    updated = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="{REFRESH_SECONDS}">
<title>Bench2Drive · 评测进度</title>
<style>
body{{font:15px/1.6 system-ui,sans-serif;background:#f5f7fa;color:#162c40;margin:3% auto;padding:0 3%;max-width:1400px}}
header{{font-weight:650;letter-spacing:.05em;color:#246655}}h1{{font-size:26px;margin:5px 0}}
section{{background:white;overflow:auto;border:1px solid #d9e1e5;border-radius:9px}}
table{{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}}
td,th{{border-bottom:1px solid #e0e7eb;padding:9px 14px;text-align:left}}
th{{background:#e9eff4;color:#385065}}tr:hover{{background:#f1f8ff}}a{{color:#0366a8;text-decoration:none}}
a:hover{{text-decoration:underline}}input{{border:1px solid #bdccd7;padding:10px;margin-right:16px;width:280px;border-radius:6px}}
progress{{width:100%;height:12px;accent-color:#107e64}}.bad{{color:#b23420}}.ok{{color:#107253}}
.muted{{color:#61768b}}.run{{color:#0b62c4;font-weight:600}}
tr.running{{background:#eef6ff}}
th.sortable{{cursor:pointer;user-select:none}}th.sortable:hover{{background:#dbe7f0}}
</style>
<header>BENCH2DRIVE &nbsp; / &nbsp; {html.escape(title)} &nbsp; / &nbsp; 实时进度</header>
<h1>已完成 {done} / {total} 条路线</h1>
<progress value="{done}" max="{total}"></progress>
<p>平均驾驶得分 <b>{mean_score}</b>　平均完成率 <b>{mean_completion}</b>　终点检查通过 <b>{state['endpoint_ok']}</b>
　运行中 <b>{len(running)}</b>　等待 <b>{state['pending']}</b>　中断 <b>{len(state['stalled'])}</b></p>
<p>当前路线 <b>{html.escape(current)}</b></p>
<p class="muted">最近更新 {updated}　页面每 {REFRESH_SECONDS} 秒自动刷新。均值仅统计已完成的路线。终点检查即完成率是否达 100%，路线检查取场景日志 InRouteTest。</p>
<p><input type="search" placeholder="查找路线编号、地图或场景" oninput="for(const row of document.querySelectorAll('tbody tr')) row.hidden=!row.textContent.toLowerCase().includes(this.value.toLowerCase())"></p>
<section>
<table><thead><tr><th class="sortable" data-key="id">路线 <span class="arrow"></span></th><th class="sortable" data-key="town">地图 <span class="arrow"></span></th><th class="sortable" data-key="scenario">场景 <span class="arrow"></span></th><th class="sortable" data-key="status">状态 <span class="arrow"></span></th><th class="sortable" data-key="score">驾驶得分 <span class="arrow"></span></th><th class="sortable" data-key="completion">完成率 <span class="arrow"></span></th><th class="sortable" data-key="endpoint">终点检查 <span class="arrow"></span></th><th class="sortable" data-key="inroute">路线检查 <span class="arrow"></span></th><th class="sortable" data-key="collisions">碰撞 <span class="arrow"></span></th><th>Demo</th><th>详情</th></tr></thead><tbody>
{chr(10).join(rows)}
</tbody></table></section>
<script>
// 通用表头排序：数值列按大小、文本列按字典序；缺失值的行始终排在最后。
// 排序列与方向存入 sessionStorage，自动刷新后保持。
const NUMERIC = new Set(['id', 'status', 'score', 'completion', 'endpoint', 'inroute', 'collisions']);
function sortBy(key, desc) {{
  const tbody = document.querySelector('tbody');
  const rows = Array.from(tbody.rows);
  rows.sort((a, b) => {{
    const va = a.dataset[key], vb = b.dataset[key];
    if (va === undefined && vb === undefined) return 0;
    if (va === undefined) return 1;
    if (vb === undefined) return -1;
    const cmp = NUMERIC.has(key) ? va - vb : va.localeCompare(vb, 'zh-CN');
    return desc ? -cmp : cmp;
  }});
  for (const row of rows) tbody.appendChild(row);
  for (const th of document.querySelectorAll('th.sortable'))
    th.querySelector('.arrow').textContent =
      th.dataset.key === key ? (desc ? '▼' : '▲') : '';
}}
let sortKey = sessionStorage.getItem('sortKey');
let sortDesc = sessionStorage.getItem('sortDesc') === '1';
if (sortKey) sortBy(sortKey, sortDesc);
for (const th of document.querySelectorAll('th.sortable')) {{
  th.title = '点击排序';
  th.addEventListener('click', () => {{
    const key = th.dataset.key;
    // 同一列再点切换方向；新列默认升序（驾驶得分默认降序，方便找低分路线）。
    sortDesc = key === sortKey ? !sortDesc : key === 'score';
    sortKey = key;
    sessionStorage.setItem('sortKey', sortKey);
    sessionStorage.setItem('sortDesc', sortDesc ? '1' : '0');
    sortBy(sortKey, sortDesc);
  }});
}}
</script></html>
"""


def build_page(out_dir: Path, route_dir: Path) -> str:
    state = collect_state(out_dir, load_route_meta(route_dir))
    page = render_html(state, detect_title(out_dir))
    (out_dir / "index.html").write_text(page, encoding="utf-8")
    return page


class DashboardHandler(SimpleHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            page = build_page(self.directory_path, self.route_dir).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(page)
            return
        super().do_GET()

    def log_message(self, fmt, *args):  # keep the console quiet
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Parallel evaluation output directory (contains routes/ and logs/).")
    parser.add_argument("--route-dir", type=Path,
                        default=Path("src/lead/routes/benchmark_routes/bench2drive"),
                        help="Directory of route XML files defining the full route set.")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--once", action="store_true",
                        help="Only regenerate index.html once, then exit.")
    args = parser.parse_args()
    out_dir = args.output_dir.absolute()
    route_dir = args.route_dir.absolute()

    if args.once:
        build_page(out_dir, route_dir)
        print(f"index.html regenerated in {out_dir}")
        return

    served_dir, routes_src = out_dir, route_dir

    class Handler(DashboardHandler):
        directory_path = served_dir
        route_dir = routes_src

    server = ThreadingHTTPServer((args.host, args.port), partial(Handler, directory=str(out_dir)))
    print(f"Dashboard serving {out_dir} (refresh every {REFRESH_SECONDS}s) at: \n http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
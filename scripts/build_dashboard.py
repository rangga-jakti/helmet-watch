"""Build a one-page static dashboard from the event database.

Open dashboard.html in any browser. No server and no build step: the data
is baked into the page when this script runs, which keeps the demo easy
to share as a single file.
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from helmet_watch.store import EventStore  # noqa: E402


def main() -> None:
    store = EventStore(ROOT / "data" / "events.db")
    stats = store.stats()
    events = store.list_events(limit=200)
    demo_stats = {}
    stats_path = ROOT / "demo" / "stats.json"
    if stats_path.exists():
        demo_stats = json.loads(stats_path.read_text())
    real = demo_stats.get("real_clip", {})
    crossings = real.get("crossings", {})

    max_hour = max([h["count"] for h in stats["events_per_hour"]], default=0)
    bars = "".join(
        f'<div class="bar-row"><span>hour {h["hour"]}</span>'
        f'<div class="bar" style="width:{(h["count"] / max_hour * 100) if max_hour else 0:.0f}%"></div>'
        f'<strong>{h["count"]}</strong></div>'
        for h in stats["events_per_hour"]
    ) or '<p class="muted">No events recorded yet.</p>'

    rows = "".join(
        "<tr>"
        f"<td>{e['id']}</td><td>#{e['track_id']}</td>"
        f"<td>{e['timestamp_s']:.1f}s</td><td>{e['frame_index']}</td>"
        f"<td>{e['confidence']:.2f}</td>"
        f"<td>{e['votes_no_helmet']}/{e['votes_total']}</td>"
        f"<td>{html.escape(Path(e['evidence_path']).name if e['evidence_path'] else '-')}</td>"
        "</tr>"
        for e in events
    ) or '<tr><td colspan="7" class="muted">No events recorded yet.</td></tr>'

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>helmet-watch dashboard</title>
<style>
  body {{ font-family: system-ui, sans-serif; background: #0f1720; color: #e6edf3;
         margin: 0; padding: 32px; }}
  h1 {{ font-size: 24px; margin: 0 0 4px; }}
  .muted {{ color: #8fa3b5; }}
  .cards {{ display: flex; gap: 16px; flex-wrap: wrap; margin: 24px 0; }}
  .card {{ background: #16212c; border: 1px solid #24344a; border-radius: 10px;
           padding: 16px 20px; min-width: 170px; }}
  .card .value {{ font-size: 32px; font-weight: 700; }}
  .card .name {{ color: #8fa3b5; font-size: 13px; text-transform: uppercase;
                 letter-spacing: 0.06em; }}
  table {{ border-collapse: collapse; width: 100%; background: #16212c;
           border: 1px solid #24344a; border-radius: 10px; overflow: hidden; }}
  th, td {{ text-align: left; padding: 10px 14px; font-size: 14px; }}
  th {{ color: #8fa3b5; border-bottom: 1px solid #24344a; }}
  .bar-row {{ display: flex; align-items: center; gap: 12px; margin: 6px 0; }}
  .bar-row span {{ width: 70px; color: #8fa3b5; font-size: 13px; }}
  .bar {{ height: 16px; background: #2dd4bf; border-radius: 3px; min-width: 2px; }}
  section {{ margin-top: 32px; }}
  h2 {{ font-size: 17px; }}
</style>
</head>
<body>
<h1>helmet-watch dashboard</h1>
<p class="muted">Violation events and traffic counts from the latest demo run.
Helmet events in this run come from the synthetic logic test; the real clip
uses a base COCO model with no helmet class.</p>
<div class="cards">
  <div class="card"><div class="value">{stats['total_events']}</div>
    <div class="name">violation events</div></div>
  <div class="card"><div class="value">{real.get('unique_tracks', '-')}</div>
    <div class="name">tracks in real clip</div></div>
  <div class="card"><div class="value">{sum(v.get('down',0)+v.get('up',0) for v in crossings.values())}</div>
    <div class="name">line crossings</div></div>
  <div class="card"><div class="value">{real.get('processing_fps', '-')}</div>
    <div class="name">processing fps</div></div>
</div>
<section>
<h2>Events per hour</h2>
{bars}
</section>
<section>
<h2>Violation events</h2>
<table>
<tr><th>id</th><th>track</th><th>time</th><th>frame</th><th>confidence</th>
<th>votes</th><th>evidence</th></tr>
{rows}
</table>
</section>
</body>
</html>
"""
    out = ROOT / "dashboard.html"
    out.write_text(page)
    print(f"wrote {out} with {stats['total_events']} events")


if __name__ == "__main__":
    main()

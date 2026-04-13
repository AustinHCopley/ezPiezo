"""Live text dashboard for a training run.

Tails a trainer log file, parses epoch lines, and re-renders a summary
table with ASCII sparklines.  Pure stdlib — no deps.

Usage:
    python scripts/watch_training.py [log_path]

Default log path: /tmp/gs_train.log
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import time
from dataclasses import dataclass, field

EPOCH_RE = re.compile(
    r"\[\s*(?P<epoch>\d+)/(?P<total>\d+)\]\s*"
    r"train:\s*(?P<train>[^|]+?)\s*\|\s*"
    r"val:\s*(?P<val>[^|]+?)\s*\|\s*"
    r"lr=(?P<lr>\S+)(?P<star>\s*\*)?"
)
METRIC_RE = re.compile(r"(\w+)=([\d.]+%?)")
SETUP_RE = re.compile(r"^(Device|Clips|Windows|Samples|Quality class weights):.*")
BEST_RE = re.compile(r"^Best val loss:.*")
STOP_RE = re.compile(r"Early stopping|Best val loss")

SPARK_CHARS = " ▁▂▃▄▅▆▇█"


@dataclass
class EpochRow:
    epoch: int
    total: int
    train: dict[str, float]
    val: dict[str, float]
    lr: float
    improved: bool


@dataclass
class RunState:
    setup_lines: list[str] = field(default_factory=list)
    rows: list[EpochRow] = field(default_factory=list)
    finished_msg: str | None = None
    started_at: float = field(default_factory=time.time)


def _parse_metric(s: str) -> float:
    s = s.strip()
    if s.endswith("%"):
        return float(s[:-1]) / 100.0
    return float(s)


def _parse_metric_blob(blob: str) -> dict[str, float]:
    return {k: _parse_metric(v) for k, v in METRIC_RE.findall(blob)}


def parse_line(line: str, state: RunState) -> None:
    line = line.rstrip()
    if not line:
        return
    m = EPOCH_RE.search(line)
    if m:
        state.rows.append(
            EpochRow(
                epoch=int(m.group("epoch")),
                total=int(m.group("total")),
                train=_parse_metric_blob(m.group("train")),
                val=_parse_metric_blob(m.group("val")),
                lr=float(m.group("lr")),
                improved=bool(m.group("star")),
            )
        )
        return
    if BEST_RE.match(line) or STOP_RE.search(line):
        state.finished_msg = line
        return
    if SETUP_RE.match(line):
        state.setup_lines.append(line)


def sparkline(values: list[float], width: int = 40) -> str:
    if not values:
        return ""
    if len(values) > width:
        step = len(values) / width
        values = [values[int(i * step)] for i in range(width)]
    lo, hi = min(values), max(values)
    rng = hi - lo if hi > lo else 1.0
    chars = []
    for v in values:
        idx = int(round((v - lo) / rng * (len(SPARK_CHARS) - 1)))
        chars.append(SPARK_CHARS[idx])
    return "".join(chars)


def _fmt(v: float, pct: bool) -> str:
    return f"{v:.1%}" if pct else f"{v:.4f}"


def _fmt_duration(secs: float) -> str:
    m, s = divmod(int(secs), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def render(state: RunState) -> str:
    width = shutil.get_terminal_size((100, 40)).columns
    lines: list[str] = []

    if state.rows:
        last = state.rows[-1]
        elapsed = time.time() - state.started_at
        per_epoch = elapsed / len(state.rows) if state.rows else 0
        eta = per_epoch * (last.total - last.epoch) if per_epoch else 0
        header = (
            f"Epoch {last.epoch}/{last.total}  "
            f"elapsed {_fmt_duration(elapsed)}  "
            f"ETA {_fmt_duration(eta)}  "
            f"lr={last.lr:.2e}"
        )
    else:
        header = "Waiting for first epoch…"
    lines.append("\033[1m" + header + "\033[0m")

    if state.setup_lines:
        lines.append("")
        for s in state.setup_lines:
            lines.append("  " + s)

    if not state.rows:
        lines.append("")
        lines.append("(no epochs yet)")
        return "\n".join(lines)

    last = state.rows[-1]
    metric_order: list[tuple[str, bool]] = [
        ("loss", False),
        ("root", True),
        ("qual", True),
        ("chord", True),
        ("bass", True),
        ("pitchF1", True),
    ]

    lines.append("")
    lines.append(f"  {'metric':<10}  {'train':>9}  {'val':>9}  {'trend (val)':<42}")
    lines.append(f"  {'-'*10}  {'-'*9}  {'-'*9}  {'-'*42}")
    for name, is_pct in metric_order:
        if name not in last.val and name not in last.train:
            continue
        tr = last.train.get(name)
        vl = last.val.get(name)
        tr_s = _fmt(tr, is_pct) if tr is not None else "—"
        vl_s = _fmt(vl, is_pct) if vl is not None else "—"
        trend_vals = [r.val[name] for r in state.rows if name in r.val]
        trend = sparkline(trend_vals, width=min(40, max(1, width - 40)))
        lines.append(f"  {name:<10}  {tr_s:>9}  {vl_s:>9}  {trend}")

    best_loss_idx = min(range(len(state.rows)), key=lambda i: state.rows[i].val.get("loss", float("inf")))
    best = state.rows[best_loss_idx]
    lines.append("")
    lines.append(
        f"  Best val loss: {best.val['loss']:.4f} @ epoch {best.epoch}  "
        f"(chord={best.val.get('chord', 0):.1%}  "
        f"pitchF1={best.val.get('pitchF1', 0):.1%}  "
        f"bass={best.val.get('bass', 0):.1%})"
    )

    stalled = sum(1 for r in state.rows[best_loss_idx + 1 :])
    if stalled:
        lines.append(f"  Epochs since improvement: {stalled}")

    if state.finished_msg:
        lines.append("")
        lines.append("\033[1;32m" + state.finished_msg + "\033[0m")
    return "\n".join(lines)


def watch(log_path: str, refresh: float = 1.0) -> None:
    state = RunState()
    pos = 0

    while True:
        try:
            with open(log_path) as f:
                f.seek(pos)
                for line in f:
                    parse_line(line, state)
                pos = f.tell()
        except FileNotFoundError:
            pass

        os.system("clear")
        print(f"\033[2mwatching {log_path}  (Ctrl-C to exit)\033[0m")
        print(render(state))

        if state.finished_msg and state.rows and state.rows[-1].epoch == state.rows[-1].total:
            break
        try:
            time.sleep(refresh)
        except KeyboardInterrupt:
            print()
            return


def main() -> None:
    log_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/gs_train.log"
    try:
        watch(log_path)
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()

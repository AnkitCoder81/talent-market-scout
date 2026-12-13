"""Drives the graph, handles pause/resume and writes output files.
Used by the CLI, the sample generator, the tests and (in spirit) the Streamlit UI."""
from __future__ import annotations

import csv
import json
import uuid
from pathlib import Path
from typing import Callable, Iterator, Optional

from langgraph.types import Command

from . import config as cfg


def make_config(thread_id: str, user_id: str = "default") -> dict:
    c = {"configurable": {"thread_id": thread_id, "user_id": user_id}}
    if cfg.MAX_CONCURRENCY:
        c["max_concurrency"] = cfg.MAX_CONCURRENCY   # throttles parallel Send workers
    return c


def stream_until_pause(app, payload, config) -> Iterator[tuple[str, object]]:
    """Yield ("node", name) per completed node, then ("interrupt", value) if the graph paused.
    `payload` is the initial input dict, or Command(resume=...) to continue a paused thread."""
    for chunk in app.stream(payload, config, stream_mode="updates"):
        for key, val in chunk.items():
            if key == "__interrupt__":
                yield "interrupt", val[0].value
            else:
                yield "node", key


def run_scout(app, request: dict, *, answer_fn: Callable[[dict], object], thread_id: Optional[str] = None,
              user_id: str = "default", require_plan_approval: bool = False,
              on_node: Optional[Callable[[str], None]] = None) -> dict:
    """Run to completion. `answer_fn(interrupt_payload)` returns the resume value for each pause."""
    config = make_config(thread_id or str(uuid.uuid4()), user_id)
    payload: object = {"request": request, "require_plan_approval": require_plan_approval}
    while True:
        paused = None
        for kind, val in stream_until_pause(app, payload, config):
            if kind == "node" and on_node:
                on_node(val)
            elif kind == "interrupt":
                paused = val
        if paused is None:
            return app.get_state(config).values
        payload = Command(resume=answer_fn(paused))   # same thread_id -> resumes from the pause


def save_outputs(state: dict, out_dir: str | Path) -> Path:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "brief.md").write_text(state.get("brief_markdown", ""), encoding="utf-8")
    brief = state.get("brief")
    (out / "brief.json").write_text(json.dumps(brief, indent=2, ensure_ascii=False), encoding="utf-8")
    qa = state.get("clarifications", [])
    (out / "questions.json").write_text(json.dumps(qa, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(out / "evidence.csv", "w", newline="", encoding="utf-8") as f:   # traceability: which postings were counted
        w = csv.writer(f)
        w.writerow(["id", "title", "company", "location", "created", "age_days", "annual_salary", "salary_status", "url"])
        for p in state.get("analysis_set", []):
            w.writerow([p["id"], p["title"], p["company"], p["location"], p.get("created"),
                        round(p["age_days"], 1) if p.get("age_days") is not None else "",
                        round(p["annual_salary"]) if p.get("annual_salary") else "", p.get("salary_status"), p.get("url")])
    return out

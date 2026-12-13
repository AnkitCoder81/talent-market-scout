"""Generate the two required sample runs with REAL keys:

    python make_samples.py

Run 1: a clear request that goes straight through.
Run 2: an ambiguous request that triggers the clarifying pause. Answers are supplied by a
small keyword-based script so the run is reproducible whatever questions the model asks.
Refuses to run in offline mode so synthetic data can never end up in samples/.
"""
import sys

from scout import config as cfg
from scout.graph import build_graph
from scout.runner import run_scout, save_outputs


def scripted(payload: dict):
    if payload["type"] == "approve_plan":
        return True
    answers = []
    for q in payload["questions"]:
        ql = q.lower()
        if any(w in ql for w in ("engineer", "kind", "type of", "discipline", "field", "domain", "role")):
            answers.append("Software engineer")
        elif any(w in ql for w in ("texas", "state", "city", "location", "area", "region")):
            answers.append("All of Texas")
        else:
            answers.append("Software engineering roles across all of Texas")
    return answers


def main() -> int:
    if cfg.OFFLINE:
        print("Refusing: SCOUT_OFFLINE=1 produces synthetic data. Unset it and set real keys in .env.")
        return 1
    app = build_graph()
    for name, req in (("01_clear_data_analyst_bangalore", {"role": "Data Analyst", "location": "Bangalore"}),
                      ("02_ambiguous_engineer_texas", {"role": "Engineer", "location": "Texas"})):
        print(f"Running {name} ...")
        st = run_scout(app, req, answer_fn=scripted, on_node=lambda n: print("  -", n))
        save_outputs(st, f"samples/{name}")
        print("  status:", st.get("status"), "| questions asked:", len(st.get("clarifications", [])))
    print("Done. Review samples/ before committing: read each brief and spot-check evidence.csv.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

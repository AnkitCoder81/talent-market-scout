# Sample runs

Generate them with real keys (this overwrites the folders below):

```bash
python make_samples.py
```

| Folder | Request | Expectation |
|---|---|---|
| `01_clear_data_analyst_bangalore/` | "Data Analyst, Bangalore" | goes straight through, no questions |
| `02_ambiguous_engineer_texas/` | "Engineer, Texas" | pauses, asks clarifying questions, resumes |

Each folder holds `brief.json`, `brief.md`, `questions.json` (the questions asked and the answers given)
and `evidence.csv` (every posting counted, with a link, so any number can be traced).

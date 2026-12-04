<div align="center">

# AI-Assisted Aircraft Health Diagnostic System

Watches simulated jet-engine sensor data, flags engines that are wearing out,<br>
estimates how many flights they have left and drafts a report for an engineer to review.

[![Live demo](https://img.shields.io/badge/Live_demo-open_the_app-0EA5E9?style=for-the-badge&logo=streamlit&logoColor=white)](https://aircraft-health-diagnostic.streamlit.app)

[![Python](https://img.shields.io/badge/Python-3.12-0B2545?logo=python&logoColor=white)](#run-it-locally)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.68-13447A?logo=streamlit&logoColor=white)](https://aircraft-health-diagnostic.streamlit.app)
[![Data](https://img.shields.io/badge/Data-NASA_C--MAPSS-38BDF8)](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data)
[![Tests](https://img.shields.io/badge/Tests-69-0369A1)](#tests)
[![Screenshots](https://github.com/calisthenictam/ai-assisted-aircraft-health-diagnostic-system/actions/workflows/screenshots.yml/badge.svg)](https://github.com/calisthenictam/ai-assisted-aircraft-health-diagnostic-system/actions/workflows/screenshots.yml)

<a href="https://aircraft-health-diagnostic.streamlit.app"><img src="docs/demo.gif" alt="Picking an engine on the plane, then running an investigation" width="900"></a>

<sub>Picking an engine on the plane, then running an investigation. Click the GIF to open the app.</sub>

</div>

> Portfolio project on simulated NASA engine data. The airline and its 50 aircraft are made up. Not for real maintenance decisions.

## The story behind it

Jet engines rarely fail out of nowhere. They wear out slowly, and the clues are spread over many small readings.

Take NASA test engine 46, which flies here as **B787-23, engine 2**. For most of its recorded life nothing stands out. Then a few temperatures and pressures start drifting, each by a tiny amount per flight. On any single day you would look at the numbers and move on. Put the flights side by side, though, and the drift is obvious. At flight 127 it has lasted three flights in a row, which is the point where the app raises an alert. By its last recorded flight, 146, the app estimates 47 flights left. NASA's true answer is also 47.

That gap between "every reading looks fine" and "this engine is wearing out" is what this project is about.

## Why I built it

Working in aviation has been a goal of mine for a long time. I wanted to understand how engine health monitoring works from start to finish: raw sensor data, spotting a problem, estimating how long is left, and turning it into a report a maintenance engineer could actually use. Building it was the best way to learn, and putting it online means anyone can click through it instead of reading about it.

It is a learning and portfolio project. Everything runs on public NASA data, and every final decision is left to a person.

## How it works

```mermaid
flowchart TD
    A["Engine sensor data (NASA C-MAPSS)"] --> B["Check and clean"]
    B --> C["Spot unusual behaviour"]
    C --> D["Estimate flights left"]
    D --> E["Investigate in 6 steps"]
    E --> F["Report (Markdown / PDF)"]
    F --> G["Engineer reviews and decides"]
    R["Public NASA / FAA references"] -.-> E
    L["Optional LLM, wording only"] -.-> F
    classDef data fill:#0B2545,color:#fff,stroke:#0B2545
    classDef step fill:#E0F2FE,color:#0B2545,stroke:#38BDF8
    classDef person fill:#0EA5E9,color:#fff,stroke:#0369A1
    classDef side fill:#fff,color:#13447A,stroke:#94A3B8,stroke-dasharray:5
    class A data
    class B,C,D,E,F step
    class G person
    class R,L side
```

1. **Read the data.** NASA's simulated engine records are checked, cleaned and stored in a small DuckDB database.
2. **Spot unusual behaviour.** A model learns what a healthy engine looks like. An engine has to look off for three flights in a row before it raises an alert.
3. **Estimate remaining life.** A second model predicts how many flights are left, with a range ("47, probably 28 to 68").
4. **Investigate.** Six steps run in order: open the case, list possible causes, look up public NASA/FAA references, check everything against the raw data, suggest who should review it, and write the report.
5. **A person decides.** Every report starts as "pending human review".

It runs without any paid service. With an optional LLM API key, the summaries are reworded in plainer language; the numbers are still calculated and checked by code.

## Try it in a minute

The app is free and needs no sign-up. If nobody has used it for a while, give it about a minute to wake up.

| | Do this | You'll see |
|---|---|---|
| 1 | Open [Aircraft Health](https://aircraft-health-diagnostic.streamlit.app/Aircraft_Health) and click an engine on the plane | Its sensor history and how many flights it has left |
| 2 | Open [Diagnostic Centre](https://aircraft-health-diagnostic.streamlit.app/Diagnostic_Centre) and press **Run investigation** | A step-by-step check of B787-23 engine 2 and a short verdict |
| 3 | Open [Simulated Telemetry](https://aircraft-health-diagnostic.streamlit.app/Simulated_Telemetry) and press **Run to first alert** | The replay stops at cycle 127, the first moment the data justifies an alert |
| 4 | Ask the [AI Assistant](https://aircraft-health-diagnostic.streamlit.app/AI_Assistant) "Why was B787-23 flagged?", then "Is it safe to dispatch?" | A sourced answer, then a polite refusal |
| 5 | Open [Diagnostic Reports](https://aircraft-health-diagnostic.streamlit.app/Diagnostic_Reports) | The saved report as a PDF, ready for a human review |

## Screenshots

Click any screenshot to open that page in the live app.

<table>
<tr>
<td width="50%"><a href="https://aircraft-health-diagnostic.streamlit.app/"><img src="docs/screenshots/01_home.jpg" alt="Home"></a><br><sub><b>Home</b></sub></td>
<td width="50%"><a href="https://aircraft-health-diagnostic.streamlit.app/Fleet_Overview"><img src="docs/screenshots/02_fleet_overview.jpg" alt="Fleet Overview"></a><br><sub><b>Fleet Overview</b></sub></td>
</tr>
<tr>
<td><a href="https://aircraft-health-diagnostic.streamlit.app/Aircraft_Health"><img src="docs/screenshots/09_aircraft_health.jpg" alt="Aircraft Health"></a><br><sub><b>Aircraft Health</b></sub></td>
<td><a href="https://aircraft-health-diagnostic.streamlit.app/Diagnostic_Centre"><img src="docs/screenshots/03_diagnostic_centre.jpg" alt="Diagnostic Centre"></a><br><sub><b>Diagnostic Centre</b></sub></td>
</tr>
<tr>
<td><a href="https://aircraft-health-diagnostic.streamlit.app/Diagnostic_Centre"><img src="docs/screenshots/04_hypotheses.jpg" alt="Possible explanations"></a><br><sub><b>Possible explanations</b></sub></td>
<td><a href="https://aircraft-health-diagnostic.streamlit.app/Predictive_Maintenance"><img src="docs/screenshots/05_predictive_maintenance.jpg" alt="Predictive Maintenance"></a><br><sub><b>Predictive Maintenance</b></sub></td>
</tr>
<tr>
<td><a href="https://aircraft-health-diagnostic.streamlit.app/Simulated_Telemetry"><img src="docs/screenshots/06_simulated_telemetry.jpg" alt="Simulated Telemetry"></a><br><sub><b>Simulated Telemetry</b></sub></td>
<td><a href="https://aircraft-health-diagnostic.streamlit.app/AI_Assistant"><img src="docs/screenshots/07_ai_assistant.jpg" alt="AI Assistant"></a><br><sub><b>AI Assistant</b></sub></td>
</tr>
<tr>
<td><a href="https://aircraft-health-diagnostic.streamlit.app/Diagnostic_Reports"><img src="docs/screenshots/08_diagnostic_reports.jpg" alt="Diagnostic Reports"></a><br><sub><b>Diagnostic Reports</b></sub></td>
<td></td>
</tr>
</table>

<sub>A GitHub Action retakes these screenshots and the GIF from the real app whenever a page changes.</sub>

## Under the hood

<details>
<summary><b>Full architecture diagram</b></summary>

```mermaid
flowchart TD
    A[NASA C-MAPSS FD001<br/>download + SHA-256 provenance] --> B[Data pipeline<br/>26-col schema validation · cleaning ·<br/>causal rolling features · RUL labels]
    K[Public NASA / FAA documents] --> L[Knowledge base build<br/>extract · clean · chunk · injection scan]
    B --> C[(DuckDB<br/>raw · features · scores · alerts ·<br/>reports · pipeline runs)]
    L --> M[MiniLM embeddings → FAISS<br/>TF-IDF fallback]
    C --> D[Model A: Isolation Forest + z-score baseline]
    C --> E[Model B: Linear / Random Forest / HGB<br/>GroupKFold by engine]
    D & E --> F[Simulated telemetry replay<br/>cycle-by-cycle scoring + alert rules]
    F --> G
    subgraph G[Investigation steps · LangGraph]
      G1[Monitoring] --> G2[Diagnostic] --> G3[Knowledge] --> G4[Verification] --> G5[Department Coordination] --> G6[Reporting]
    end
    M --> G3
    G6 --> H[Reports: Markdown / PDF<br/>human review status]
    C & G & H --> I[Streamlit dashboard<br/>8 pages incl. grounded AI assistant]
    J[Optional LLM] -. wording only, checked .-> G6
    J -.-> I
```

</details>

<details>
<summary><b>How accurate is it?</b></summary>

Remaining-life estimates, checked on NASA's 100 test engines (the models never saw these during training):

| Model | Typical error (RMSE, cycles) | Average error (MAE, cycles) | Range contains the true value |
|---|---|---|---|
| Linear regression | 20.29 | 15.65 | 79% |
| Random forest | 16.05 | 11.93 | 78% |
| Gradient boosting (used by the app) | 15.15 | 11.37 | 78% |

The app uses gradient boosting because it scored best in cross-validation on the training engines, before anyone looked at the test engines. The other two rows are there for comparison.

Unusual-behaviour detection: the share of readings flagged on the test engines, grouped by how much life each engine really had left.

| True remaining life | Readings | Flagged |
|---|---|---|
| More than 125 cycles | 7,952 | 0.7% |
| 50 to 125 cycles | 4,258 | 13.6% |
| 20 to 50 cycles | 763 | 81.4% |
| 20 cycles or fewer | 123 | 100% |

So healthy engines almost never get flagged, and engines near the end of their life almost always do. At the latest recorded cycle, 41 of the 100 engines are in the "review" group, 22 are on "watch" and 37 are normal.

</details>

<details>
<summary><b>Where the data comes from</b></summary>

- Engine data: the NASA C-MAPSS turbofan engine degradation simulation, subset FD001 (one operating condition and one type of wear, high-pressure compressor degradation). It has 100 engines run until failure for training (20,631 readings) and 100 engines cut off before failure for testing (13,096 readings), along with NASA's true remaining-life values. Source: <https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data>. Citation: A. Saxena, K. Goebel, D. Simon, N. Eklund, *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation*, PHM 2008.
- The fleet is invented. The 100 test engines are spread over 50 fictional aircraft with two engines each. Each aircraft is labelled with a familiar airliner type and its fleet number, from A320-01 to A220-50, so B787-23 is aircraft 23, a Boeing 787-9. The types are only labels: the airline, tail numbers, serial numbers and team names are made up. B787-23 engine 2 is NASA test engine 46.
- Reference library: 783 passages from 10 public documents:

| Document | Publisher |
|---|---|
| C-MAPSS dataset readme | NASA |
| Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation (2008) | NASA |
| C-MAPSS User's Guide (NASA/TM-2007-215026) | NASA |
| Metrics for Offline Evaluation of Prognostic Performance (2010) | NASA |
| Developing Deep Learning Models for System RUL Predictions (2022) | NASA |
| Gas Turbine Propulsion; Combustion (Beginner's Guide to Aeronautics) | NASA Glenn |
| AC 120-16G, Air Carrier Maintenance Programs | FAA |
| AC 120-17B, Reliability Program Methods | FAA |
| Sensor definitions (from Saxena et al. 2008, Table 2) | compiled locally |

The library contains no manufacturer manuals, repair procedures or proprietary material. When it has nothing relevant, the app says so.

</details>

## What it won't do

It never says whether an aircraft is airworthy or safe to fly, and it never gives repair steps. Those calls belong to qualified people working from approved data. The data is simulated, the remaining-life estimate is off by about 15 flights on average, and the alert settings are demo values nobody has certified.

## Run it locally

Needs Python 3.11 or 3.12.

```bash
git clone https://github.com/calisthenictam/ai-assisted-aircraft-health-diagnostic-system.git
cd ai-assisted-aircraft-health-diagnostic-system
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The first start builds the database in about a minute. To rebuild everything by hand, run `python scripts/build_all.py`. If the NASA download is blocked, get `CMAPSSData.zip` yourself and run `python scripts/build_all.py --zip path/to/CMAPSSData.zip`.

<details>
<summary><b>Settings</b></summary>

Settings go in `.env` locally or in Streamlit secrets when hosted:

| Variable | Default | Purpose |
|---|---|---|
| `LLM_API_KEY` | empty | Turns on the optional LLM wording. Never commit it |
| `LLM_PROVIDER` | built in | `none` forces plain mode |
| `LLM_MODEL` | built in | Model ID to use |
| `AHAI_RETRIEVER` | `faiss` | `tfidf` uses the lighter search method |
| `AHAI_DB_PATH` | `database/aircraft_health.duckdb` | Database location |
| `AHAI_REPORT_DIR` | `reports/generated` | Where report files are saved |

</details>

<details>
<summary><b>Deploy your own copy on Streamlit Cloud</b></summary>

1. Push the repository to GitHub. `.gitignore` keeps out `.env`, `.streamlit/secrets.toml`, the database, logs, generated reports and downloaded documents. The small files a deployment needs are committed: the FD001 text files (about 6 MB), model files (about 1.5 MB) and the reference index (about 2 MB).
2. On <https://share.streamlit.io>, choose Create app, pick the repository, branch `main` and main file `app.py`, and set Python to 3.12 under Advanced settings.
3. Optionally add secrets:
   ```toml
   LLM_API_KEY = "your-key"
   ```
4. Deploy. The first start builds the database in about 30 to 60 seconds and downloads the small MiniLM search model. If that download fails, the app switches to the simpler TF-IDF search on its own.

`requirements.txt` installs the CPU-only build of PyTorch to keep the hosted app small.

</details>

<details>
<summary><b>Technical details: pipeline, models and investigation</b></summary>

| Layer | Technology |
|---|---|
| Data and features | Python 3.12, pandas, NumPy (exact trailing windows via `sliding_window_view`) |
| Storage | DuckDB, a single file created on first run |
| Models | scikit-learn: IsolationForest, LinearRegression, RandomForest, HistGradientBoosting |
| Retrieval | sentence-transformers `all-MiniLM-L6-v2` with a FAISS `IndexFlatIP`; TF-IDF fallback |
| Investigation | LangGraph `StateGraph` with an output check after every step |
| LLM (optional) | Any supported LLM via API key, used only for wording |
| Interface | Streamlit and Plotly; PDF reports with fpdf2 |

#### Data pipeline (`pipelines/`)

1. Validates the 26-column schema and counts missing, non-numeric and infinite values, duplicate rows, duplicate (engine, cycle) pairs, non-positive cycles, cycle gaps and sort order.
2. Cleans the data: converts to numbers, drops duplicates, sorts, and fills gaps only from earlier readings of the same engine, never from later ones.
3. Drops features that do not vary in the training data (relative standard deviation below 1e-5, or two or fewer distinct values). This removes `op_setting_3, s1, s5, s6, s10, s16, s18, s19` and keeps 14 sensors.
4. Computes features that look only backwards in time: 5- and 15-cycle averages, 15-cycle standard deviation and a 20-cycle trend slope. They are calculated exactly, so the live replay and the batch calculation give identical results (tested).
5. Labels: training remaining life is last cycle minus current cycle, capped at 125. Test labels from `RUL_FD001.txt` are used only for evaluation.

#### Model A: anomaly detection (`models/anomaly.py`)

- An Isolation Forest is fitted on cycles 5 to 50 (treated as healthy) of 80 training engines.
- The alert threshold (0.588) is the 99.5th percentile of scores on the healthy cycles of the other 20 training engines.
- A second check compares each sensor's 5-cycle average with the healthy baseline and flags a reading when at least 2 sensors are more than 3 standard deviations away.
- An alert needs the condition to last 3 cycles in a row. The batch scoring and the replay share the same alert logic.

#### Model B: remaining useful life (`models/rul.py`)

- Three candidates: linear regression, random forest and histogram gradient boosting.
- Model choice uses 5-fold cross-validation grouped by engine, so no engine appears in both the training and validation part of a fold. The code asserts this and a test checks it.
- Cross-validation RMSE: linear 18.44 ± 0.87, random forest 14.37 ± 0.40, gradient boosting 14.11 ± 0.41 (selected).
- The selected model is refitted on all training engines and evaluated once on the official test set at each engine's last cycle.
- The 80% range comes from cross-validation errors, grouped by the size of the prediction.

#### Investigation steps (`agents/`)

Each step's output is checked against a fixed structure (`agents/validation.py`); a malformed output stops the run before it can reach a report.

| Step | Job | Safeguard |
|---|---|---|
| 1. Monitoring | Scores the engine at the chosen cycle, opens an event with priority P1 to P4, open alerts and sensor deviations | The estimate must sit inside its own range; all values must be finite |
| 2. Diagnostic | Tests each sensor's trend and builds hypotheses: H1 progressive wear (compared with the wear pattern learned from training engines), plus H2 sensor fault, H3 operating conditions, H4 normal engine-to-engine variation, H5 data quality | At least one alternative explanation is required |
| 3. Knowledge | Searches the reference library and attaches citations | Retrieved text is treated as untrusted data; instruction-like text is flagged and blanked out, never followed |
| 4. Verification | Re-reads raw data, re-scores with the models, checks a longer 60-cycle trend and the references; gives each hypothesis a status and an overall confidence | Steps agreeing with each other is not treated as proof |
| 5. Coordination | Suggests review teams: Maintenance Control Centre, Powerplant Engineering, Reliability Engineering, Maintenance Planning, Data Engineering | Rule-based, explained, and labelled illustrative |
| 6. Reporting | Writes the structured report | Deterministic by default; an optional LLM summary is thrown away if it contains decision language |

#### Optional LLM wording

Set `LLM_API_KEY` to let an LLM reword report summaries and assistant answers. Facts are computed first and the model is asked only to rephrase them. Retrieved passages are passed in as clearly marked untrusted documents. Any error, refusal, timeout or unsafe wording falls back to the plain text. `LLM_PROVIDER=none` turns the feature off even when a key is set.

</details>

## Tests

```bash
python -m pytest -q
```

<details>
<summary><b>What the tests cover</b></summary>

69 tests, all passing, in about 30 seconds. They build their own temporary database and never touch the app's. They cover:

- data checks: wrong column counts, missing, non-numeric and infinite values, duplicates and gaps
- no use of future data in features, no mixing between engines, correct remaining-life labels
- engines kept apart in cross-validation, model choice made without the test set, reported scores reproducible
- healthy versus worn engines told apart, the three-cycle alert rule, replay matching batch results
- search results with citations, "insufficient evidence" for unrelated questions, detection of instructions hidden in documents
- the full six-step investigation on test engine 46 (B787-23 engine 2), rejection of malformed step outputs, team-routing rules, behaviour with no API key or a bad LLM response
- the assistant refusing airworthiness, dispatch, deferral, repair and return-to-service questions, and ignoring injected instructions
- report structure, PDF export, saving and human review
- every dashboard page rendering, plus a live investigation and a chat

</details>

<details>
<summary><b>Repository layout</b></summary>

```
app.py                    Streamlit entry point and page menu
pages/                    the eight dashboard pages
core/                     settings, styling, cached data access, charts
pipelines/                download, validation, features, fleet, processing, scoring, replay
models/                   anomaly, remaining life, alerts, training; artifacts/ holds the trained models
agents/                   the six investigation steps, the workflow graph, the chat assistant and the optional LLM client
knowledge_base/           source list, build script, injection screening, search, index/
reports/                  Markdown and PDF reports, register and review
database/                 DuckDB access
data/raw, data/processed  NASA FD001 files with provenance; feature list
scripts/build_all.py      rebuild everything with one command
scripts/take_screenshots.py  retake the README screenshots and demo GIF
tests/                    pytest suite
docs/                     implementation notes and screenshots
```

More on design decisions and bugs fixed along the way: [docs/IMPLEMENTATION_NOTES.md](docs/IMPLEMENTATION_NOTES.md).

</details>

---

<sub>Independent educational portfolio project inspired by aviation health-monitoring concepts. Uses simulated engine data. Not intended for operational aircraft maintenance or safety decisions. NASA C-MAPSS data courtesy of the NASA Prognostics Center of Excellence. FAA advisory circulars are public U.S. government documents. Trademarks belong to their owners; mentioning them implies no endorsement.</sub>

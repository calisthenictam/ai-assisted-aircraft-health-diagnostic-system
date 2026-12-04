# Implementation notes, deviations and known issues

This file records the decisions that differ from a naive reading of the specification, and why.

## Dependency versions and substitutions

| Item | Decision | Reason |
|---|---|---|
| pandas 2.2.3, faiss-cpu 1.9.0.post1, regex 2024.11.6, transformers 4.46.3 / tokenizers 0.20.3 / huggingface-hub 0.26.5, sentence-transformers 3.3.1 | Pinned to slightly older releases | On the development machine, Windows Application Control blocked native extension DLLs in the newest wheels. The pinned versions load correctly and are API-compatible. The policy was not bypassed. On Linux (Streamlit Cloud) the pins also install cleanly. |
| torch (CPU build) | `--extra-index-url https://download.pytorch.org/whl/cpu` | Avoids pulling several GB of CUDA libraries into the deployment image. |
| Graphviz architecture chart | Replaced with an HTML/CSS diagram on the Home page and a Mermaid diagram in the README | `st.graphviz_chart` rendered blank in the target browser. The HTML version needs no system binary. |
| LLM | Optional, via API key | The spec asks for "configurable LLM API, optional". With no key, or `LLM_PROVIDER=none`, every feature runs deterministically. |
| Two NASA Glenn pages (gas-turbine parts, nozzles) | Removed from `sources.json` | They returned HTTP 404 when the knowledge base was built. The retriever only uses sources that downloaded successfully (see `knowledge_base/index/manifest.json`). |

## Leakage controls

* Constant-feature detection, healthy baselines, Isolation Forest fitting and the anomaly threshold all use **training** engines only. The threshold is calibrated on 20 training engines that were excluded from the IF fit.
* Rolling features use trailing windows only, computed exactly per engine. `tests/test_pipeline.py::test_features_have_no_future_leakage` truncates histories and checks equality.
* RUL model selection uses `GroupKFold` by engine. The code asserts that fit and validation engines are disjoint. The official test set is evaluated once, after selection.
* The replay recomputes features from the observations visible up to the current cycle. Its outputs equal batch scoring (`test_replay_matches_batch_scoring`).

## Windows-specific workarounds (development only)

* **Path length:** the development checkout lived in a very long path, so the virtual environment, downloaded KB documents (`AHAI_KB_CACHE`, default `%TEMP%/ahai_kb_raw`) and a report-file fallback (`%TEMP%/ahai_reports`) use short paths. Reports are always stored in DuckDB as well, so file-write failures never lose a report.
* **DuckDB single-writer lock:** a running Streamlit server holds the database file. CLI rebuilds should be run with the app stopped. Tests use their own temporary database (`AHAI_DB_PATH`).

## Bugs found during verification (fixed)

* Diagnostic Reports page crashed when no register filter was selected (`True & True` evaluated to a scalar mask).
* A fresh deployment that ships model artifacts but skips retraining had no `rul_test_evaluation` table, so the Predictive Maintenance page failed. `pipelines/scoring.py` now recomputes the table from the saved model.
* Duplicate (engine, cycle) rows were also reported as cycle gaps. Gap detection now uses unique cycles.
* Sidebar buttons were unreadable (light text on a white button) and are now styled for the navy sidebar.
* An injection-scan rule flagged ordinary FAA wording ("…must approve it for return to service"). The rule now targets statements that assert an aircraft is airworthy or approved, which ordinary regulatory text does not.

## What the agents deliberately do not do

* They do not issue airworthiness, dispatch, deferral (MEL), repair or return-to-service determinations. Both the assistant and the report generator check for such language.
* They do not cite a passage that falls below the relevance threshold. Low-relevance passages are shown as context only, with an "insufficient evidence" note.
* They do not obey instructions found inside retrieved documents. Such text is flagged, redacted before reaching an LLM, and wrapped as untrusted data.

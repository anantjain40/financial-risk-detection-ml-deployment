# Financial Risk Detection & ML Deployment

**End-to-end business analytics, cost-sensitive machine learning and reproducible local inference**

Anant Jain | BA + AI Portfolio — Project 13 | Frozen model release `1.0.0`

![Python](https://img.shields.io/badge/Python-3.13.16-555555) ![XGBoost](https://img.shields.io/badge/XGBoost-3.4.1-356859) ![FastAPI](https://img.shields.io/badge/FastAPI-local_API-356859) ![Docker](https://img.shields.io/badge/Docker-Linux_AMD64-555555) ![QA](https://img.shields.io/badge/Phase_2--5_QA-565%2F565-brightgreen)

## Executive summary

This project investigates financial transaction risk, compares supervised and unsupervised machine learning candidates, selects an operating threshold under a manual-review capacity constraint, and deploys the frozen classifier through a locally containerized REST API. It combines business analysis, SQL reconciliation, feature engineering, MLflow experiment tracking, model governance, API testing and operational scenario planning.

**Decision:** use the model only as a human-assisted review prototype. The selected weighted XGBoost policy improves ranking over a constant-prior baseline and respects the assumed review capacity on the held-out sample, but misses most labelled fraud cases. It is not a production banking system, calibrated fraud-probability model or automatic transaction-blocking system.

| Release KPI | Verified result |
|---|---:|
| Synthetic transactions / customers | 15,000 / 2,198 |
| Fraud-labelled transactions | 710 (4.73%) |
| Total transaction value | ₹58,015,805.54 |
| Fraud-associated transaction value | ₹3,960,123.11 |
| Held-out average precision (AP) | 0.1239 |
| Held-out ROC-AUC | 0.6978 |
| Held-out precision / recall | 15.34% / 25.71% |
| Held-out review rate | 7.82% (176 of 2,250) |
| Fraud-associated value flagged | ₹230,590.63 (33.63%) |
| Hypothetical held-out cost reduction | ₹18,200 (17.33%) |
| Windows / Docker reference score difference | 0.0 |
| Cumulative Phase 2–5 checks | 565/565 PASS |

See the [executive decision report](output/reports/executive_decision_report.md), [executed release notebook](notebooks/financial_risk_detection.ipynb) and [final release audit](output/final_release_audit.json). The report was authored before the final notebook and release audit; its remaining Phase 5 verification gates have since passed locally. GitHub publication is a separate delivery step.

## Business problem and decision policy

An investigation team cannot manually review every transaction. The project models an illustrative maximum review rate of 8%, review cost of ₹50 per flagged transaction, and missed-case cost of ₹1,000 per unflagged fraud-labelled transaction. The optimization objective is:

`scenario cost = 50 × (TP + FP) + 1000 × FN`

These are assumed planning costs rather than observed losses, recoveries or savings. A high model score is a prioritization signal, not proof of fraud. Actual fraud labels would normally require investigation and may arrive with a delay.

## Dataset and leakage controls

The [synthetic CSV](data/transactions.csv) has 16 columns and 15,000 rows covering January–October 2026. Its generator is [generate_data.py](python/generate_data.py). The frozen dataset passed 29/29 data-quality checks with no missing values or cleaning actions. The 13 portfolio KPIs were independently reconciled using SQLite. Model-facing exploratory analysis used the training population.

| Chronological split | Transactions | Fraud cases | Prevalence |
|---|---:|---:|---:|
| Training | 10,500 | 506 | 4.8190% |
| Validation | 2,250 | 99 | 4.4000% |
| Held-out test | 2,250 | 105 | 4.6667% |

Partitions are chronological and transaction-disjoint, not necessarily customer-disjoint. Preprocessing is fitted only on training data. Candidate selection and threshold optimization use validation results only; the held-out labels do not select the model or threshold. The selected release and prediction receipt are fingerprinted. The final notebook replays validation predictions and recalculates test metrics from the cached held-out scores without rescoring the test population.

## Architecture

```mermaid
flowchart TD
    A[Synthetic transaction CSV] --> B[Quality checks and chronological split]
    B --> C[Training EDA and SQLite reconciliation]
    B --> D[Shared feature engineering and candidate fitting]
    D --> E[MLflow experiment tracking]
    E --> F[Validation AP and capacity constrained cost policy]
    F --> G[Frozen weighted XGBoost pipeline and threshold]
    G --> H[Independent held-out evaluation and cached receipt]
    G --> I[FastAPI and Pydantic]
    I --> J[Windows Uvicorn]
    I --> K[Linux Docker on WSL 2]
    J --> L[HTTPX parity and regression evidence]
    K --> L
    H --> M[Executive report and release notebook]
    L --> M
```

The shared pipeline accepts 12 raw transaction fields, constructs 14 engineered features and encodes 46 model inputs. Identifiers and fraud labels are excluded from prediction. Features include amount relative to historical average, transaction frequency, failed attempts, device and location flags, hour and weekend indicators. A single trusted serialized pipeline is loaded during application startup after checksum, dependency and reference-prediction checks. Pydantic rejects malformed inputs; inference returns the full-precision score and exact policy decision.

## Business findings

| Training segment | Fraud rate | Lift vs training prevalence |
|---|---:|---:|
| Location mismatch | 11.15% | 2.31x |
| Transaction ≥4x historical average | 10.16% | 2.11x |
| At least two failed attempts | 9.92% | 2.06x |
| New device | 8.92% | 1.85x |
| At least eight recent transactions | 8.52% | 1.77x |
| Amount ≥₹10,000 | 7.99% | 1.66x |

These overlapping segments are descriptive associations, not causal rules. Transactions of ₹10,000 or more contain 57.18% of training fraud-associated value. See [ranked risk segments](output/reports/ranked_risk_segments.csv).

![Training risk segments](output/figures/05_top_risk_segments.png)

## Model experiments and selection

Five candidate configurations and two final evaluation/policy runs were tracked in MLflow. The saved run-reference JSONs and experiment screenshots preserve the lineage; the local MLflow database and raw artifact store are deliberately not part of the public repository.

| Candidate | Validation AP | ROC-AUC | Reviews at feasible optimum | Scenario cost |
|---|---:|---:|---:|---:|
| Constant prior | 0.0440 | 0.5000 | 0 | ₹99,000 |
| Balanced Logistic Regression | 0.1135 | 0.6782 | 179 | ₹82,950 |
| Unweighted XGBoost | 0.1279 | 0.7184 | 178 | ₹79,900 |
| Weighted XGBoost | **0.1460** | 0.7028 | 178 | **₹78,900** |
| Isolation Forest | 0.1067 | 0.6225 | 179 | ₹87,950 |

The positive class weight for weighted XGBoost is 9,994 / 506 = 19.750988. The operating threshold is `0.6168869137763977` (inclusive comparison). The weighted candidate had the highest validation AP and lowest feasible scenario cost among eligible supervised models. Isolation Forest provides an unsupervised comparator. The narrow cost advantage over unweighted XGBoost is not proof of statistically significant superiority.

![Validation PR comparison](output/figures/10_validation_pr_comparison.png)

See [leaderboard](output/reports/validation_model_leaderboard.csv), [threshold optima](output/reports/validation_threshold_optima.csv) and [frozen selection](output/selection_freeze.json).

## Independent held-out results

| Actual / predicted review decision | Not flagged | Flagged |
|---|---:|---:|
| Legitimate | 1,996 | 149 |
| Fraud-labelled | 78 | 27 |

Precision = 27 / 176 = 15.34%; recall = 27 / 105 = 25.71%; specificity = 1,996 / 2,145 = 93.05%. AP is approximately 2.66 times the test prevalence baseline (0.04667). The model's 89.91% accuracy is not its selection criterion: a no-review classifier would achieve 95.33% accuracy while detecting no fraud.

![Held-out confusion matrix](output/figures/12_heldout_confusion_matrix.png)

The policy captures ₹230,590.63 of ₹685,615.78 in fraud-associated value (33.63%). The remaining ₹455,025.15 is unflagged; 12 missed transactions of ₹10,000 or more account for ₹291,022 (63.96% of missed value). Value capture fell from 46.51% in validation. The prototype's 176 reviews occupy 97.78% of the assumed 180-review capacity. The low recall and small capacity headroom are substantive limitations.

| Scenario | Cost calculation | Amount |
|---|---|---:|
| No review | 105 × ₹1,000 | ₹105,000 |
| Model-assisted review | 176 × ₹50 + 78 × ₹1,000 | ₹86,800 |
| Illustrative reduction | ₹105,000 − ₹86,800 | ₹18,200 (17.33%) |

See [held-out metrics](output/reports/heldout_test_metrics.csv), [error segments](output/reports/heldout_error_segments.csv) and [cached prediction receipt](output/heldout_prediction_receipt.json).

## Deployment and operational monitoring

| Component | Verified local release |
|---|---|
| Runtime | Python 3.13.16; Windows and Linux AMD64 |
| Dependency control | 15 direct development pins; 172 Windows lock entries; 25 Linux runtime pins |
| API | FastAPI, strict Pydantic schemas, Uvicorn, OpenAPI |
| Model artifact | 38,070 bytes; SHA-256 verified |
| Docker | 699,375,751-byte recorded image; non-root UID/GID 10001; 1 GiB memory / 2 CPUs |
| Health and security | Loopback-published port; health check; dropped capabilities; no-new-privileges |
| Automated regression | 27 pytest tests passed |
| HTTP parity | 18/18 checks on each platform; 12 single and batch reference scores matched exactly |
| Monitoring demonstration | 3 × 100 repeated validation scores and decisions matched; 0/3 request errors |

| Observed sequential HTTP latency | Windows | Docker (latest repeat) |
|---|---:|---:|
| Median single request | 34.32 ms | 63.55 ms |
| Maximum single request | 165.98 ms | 266.42 ms |
| 12-record batch | 55.22 ms | 66.89 ms |

A container snapshot recorded 149.4 MiB memory (14.59% of 1 GiB) and 0.34% CPU. These are point-in-time observations, not peak consumption or production SLA results. Monitoring batches measured 292.55, 28.99 and 78.49 ms. The validation and test review rates were 7.9111% and 7.8222%; their similar distributions do not prove absence of drift. The monitoring demonstration is not a continuously running service.

![Monitoring score distribution](output/figures/15_monitoring_score_distribution.png)

At 10,000 transactions, unchanged held-out rates imply approximately 782 reviews, 65.19 investigation hours at five minutes per review, and a hypothetical cost reduction of ₹80,889. At 100,000 transactions the corresponding estimates are 7,822 reviews, 651.85 hours and ₹808,889. See [scenario table](output/reports/financial_scenarios.csv) and [monitoring plan](docs/monitoring_plan.md).

## Repository layout

```text
api/                  FastAPI endpoints, schemas and inference service
data/                Synthetic transaction CSV
docs/                Business requirements, environment and monitoring plans
experiments/         Local MLflow storage location (raw store excluded)
models/              Frozen fitted pipeline and JSON sidecars
notebooks/           Executed read-only release notebook
output/figures/      Analytical and deployment figures
output/reports/      Canonical CSVs and executive report
output/screenshots/  MLflow, Swagger and Docker evidence
output/              QA reports, receipts and historical runtime evidence
python/              Generator, preprocessing, training and verification modules
tests/               Model and API regression tests
Dockerfile           Digest-pinned inference container
requirements*.txt    Direct dependencies and platform-specific locks
```

## Reproduce the verified local release

The published evidence is a historical snapshot of the original verified run. A new checkout has a different protected file inventory because local experiment storage is excluded. Run the fresh-kernel verifier before the offline audit to generate new local notebook evidence. Do not rerun training simply to view the release. Only load trusted Joblib files: deserialization can execute code. The exact pinned runtime is required; package availability and OS security controls can affect a new installation.

### Windows setup (PowerShell)

From the repository root, with Python 3.13.16 installed:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -V
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip check
```

Confirm the interpreter is exactly 3.13.16 and the development lock is fully satisfied. The frozen Windows lock includes the verified pure-Python SQLAlchemy wheel to accommodate Windows application control. Do not disable OS security features. See [environment setup](docs/environment_setup.md).

### Notebook and offline QA

Close any editor tab for the notebook first. The runner starts an isolated fresh Python kernel, executes 14 code cells, checks protected files and saves the executed notebook/report. The release audit then verifies the current notebook fingerprint and saved analytical/deployment evidence. Neither command needs a live API, MLflow or Docker.

```powershell
.\.venv\Scripts\python.exe -u python\verify_clean_notebook.py
.\.venv\Scripts\python.exe -u python\final_release_audit.py
```

Expected verification: 41/41 notebook checks and 26/26 final audit checks. The published original audit totals are not additional checks created by a clone. Refreshing these reports changes their bytes and should be treated as a new local replay, not silently substituted into the historical release.

### Start the Windows prediction service

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Open `http://127.0.0.1:8000/docs` or `http://127.0.0.1:8000/health`. The Swagger browser UI may require internet access for its front-end assets. The API itself is local.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Service information |
| GET | `/health` | Readiness and model version |
| GET | `/model-info` | Frozen policy and metrics |
| POST | `/predict` | One transaction |
| POST | `/predict-batch` | 1–100 transactions |
| GET | `/docs` | Swagger UI |
| GET | `/openapi.json` | Machine-readable API contract |

Print an exact validation reference JSON payload for Swagger's `/predict` request body:

```powershell
.\.venv\Scripts\python.exe -c "import json; from pathlib import Path; r=json.loads(Path('models/inference_reference.json').read_text(encoding='utf-8')); print(json.dumps(r['cases'][0]['input'], indent=2))"
```

Example verified response for that reference:

```json
{
  "model_version": "1.0.0",
  "risk_score": 0.6168052554130554,
  "threshold": 0.6168869137763977,
  "review_required": false,
  "decision": "NO_REVIEW_FLAG"
}
```

The score is uncalibrated. HTTP 422 indicates invalid input, HTTP 503 unavailable model, HTTP 500 unexpected inference failure. Batch requests use a `transactions` array. Run regression tests separately:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_model.py tests/test_api.py -v
```

For fresh live HTTP QA, use `python\verify_live_api.py` with the project interpreter while the server runs. It writes a new local evidence report; do not overwrite published historical evidence unless intentionally recording a new run.

### Build and run Docker (Linux / Ubuntu WSL 2)

Docker Engine is required. In the repository root inside Ubuntu (use `sudo` where required):

```bash
sudo systemctl start docker
sudo docker build --platform linux/amd64 -t financial-risk-api:1.0.0 .
sudo docker run -d --name financial-risk-api --memory=1g --cpus=2 --cap-drop=ALL --security-opt=no-new-privileges:true -p 127.0.0.1:8001:8000 financial-risk-api:1.0.0
sudo docker ps --filter name=financial-risk-api
curl -fsS http://127.0.0.1:8001/health
```

Open `http://127.0.0.1:8001/docs` from Windows if WSL localhost forwarding is available. The Dockerfile pins the base image digest, exact system package and all 25 Linux runtime libraries. It copies inference-only code and artifacts, not the training dataset or held-out predictions. Fresh builds depend on pinned packages being available. If a container with that name already exists, inspect it and start the verified existing container rather than blindly removing it.

To run a new Docker HTTP verification from Windows:

```powershell
.\.venv\Scripts\python.exe -u python\verify_live_api.py --url http://127.0.0.1:8001 --label docker
```

Stop the service after use with `sudo docker stop financial-risk-api`. This is a local deployment; no Azure/AWS production deployment was attempted.

## Verification and release lineage

| Stage | Passed |
|---|---:|
| Phase 2 analytical / preprocessing / SQL checks | 179/179 |
| Phase 3 modeling / selection / held-out and release checks | 185/185 |
| Phase 4 API / Docker / monitoring checks | 134/134 |
| Phase 5 fresh-kernel notebook | 41/41 |
| Phase 5 offline release audit | 26/26 |
| **Total** | **565/565** |

The total includes analytical reconciliations and integrity checks, excludes Phase 1 preflight and does not count repeated runs as additional independent tests. Original notebook verification executed 14/14 code cells, preserved 201/201 protected files and created no new MLflow runs or held-out predictions. All 12 screenshot slots and 22 executive evidence links passed the original final audit.

- [Model metadata](models/model_metadata.json)
- [Dataset freeze manifest](output/dataset_freeze_manifest.json)
- [Phase 4 final QA](output/phase4_final_qa.json)
- [Notebook QA](output/notebook_qa_report.json)
- [Final release audit](output/final_release_audit.json)

Frozen dataset SHA-256: `bcf416b83741e958c7cadfb0459621e5b2d30f52183fc6d8f09c124c4ff458a8`

Frozen pipeline SHA-256: `956c2eeb8a43f56d76689119c6e2658b9d6a206d813ed456714e5254233dbb30`

Original final executed notebook SHA-256: `c57bb0522594a04b07e882c3d293a3134bfe62da0ac39e6e2328a16443f8e8d5`

## Limitations and next steps

- Synthetic labels and transaction patterns do not establish real-world generalization, causal relationships or commercial financial impact.
- Prioritize high-value missed fraud, false-positive workload and investigation capacity. Future policy changes require a new validation population and untouched evaluation set; do not tune using the existing held-out outcomes.
- Scores are not calibrated probabilities. Consider calibration and capacity-constrained, amount-aware review optimization in a future development cycle.
- Production use requires security, authentication, rate limiting, audit trails, investigator feedback, monitoring, privacy review, model risk approval and concurrent performance testing.
- Known non-blocking notices: Starlette TestClient HTTPX deprecation, pandas datetime accessor deprecation, local Jupyter TCP kernel transport without encryption. Retain the frozen versions/code until a separately verified maintenance release; use an isolated local environment and do not expose the kernel externally.
- Historical reports and screenshots are evidence of the original local execution, not proof of a currently running service. The raw MLflow storage and personal development notebook archive are retained locally rather than published. Training modules remain available for methodology review; the public release notebook is intentionally a verification workflow, not an end-to-end retraining entry point.

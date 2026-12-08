# Executive Decision Report — Financial Risk Detection & ML Deployment

**Project 13 | Anant Jain | Model release 1.0.0 | December 2026**

**Decision:** retain the frozen weighted XGBoost classifier as a locally verified, human-assisted transaction-review prototype. Do not use it to autonomously block transactions or claim real-world financial savings. The model prioritizes fraud better than a constant-score benchmark and meets the assumed review capacity on the independent test sample, but misses most labelled fraud cases and a substantial share of their associated monetary value.

## 1. Executive summary

The project evaluates a synthetic dataset of 15,000 transactions from January to October 2026, spanning 2,198 customers and ₹58,015,805.54 in transaction value. Of the transactions, 710 (4.7333%) carry simulated fraud labels and account for ₹3,960,123.11 (6.8259%) of total transaction value. The dataset passed 29/29 quality checks with no missing values or cleaning actions. It was chronologically partitioned into 10,500 training, 2,250 validation and 2,250 held-out test transactions.

Five model configurations were tracked in MLflow: a constant-prior baseline, balanced Logistic Regression, unweighted XGBoost, weighted XGBoost and Isolation Forest. Weighted XGBoost achieved the highest validation Average Precision (AP, 0.1460, rounded) and the lowest feasible validation scenario cost (₹78,900) under the assumed 8% review-capacity constraint. The full-precision threshold of `0.6168869137763977` was frozen before independent test scoring. The model was not retrained or tuned using the test outcomes.

On the held-out sample, the selected policy flagged 176 transactions (7.8222%), including 27 of 105 labelled fraud cases. Precision was 15.34%, recall 25.71%, AP 0.1239 and ROC-AUC 0.6978. The review queue was 3.29 times as concentrated in labelled fraud as the overall test population. It remained within the assumed 180-review limit, with only four reviews of headroom.

The model flagged ₹230,590.63 of the ₹685,615.78 fraud-associated transaction value (33.63%), leaving ₹455,025.15 unflagged. Twelve missed transactions of ₹10,000 or more accounted for ₹291,022 (63.96%) of that missed value. Under the illustrative cost assumptions of ₹50 per review and ₹1,000 per missed fraud case, the test scenario cost was ₹86,800 versus ₹105,000 for no review, a difference of ₹18,200 (17.33%). These are hypothetical costs, not measured losses, recoveries or savings.

The frozen pipeline was independently loaded, exposed through FastAPI and deployed in an AMD64 Linux Docker container running under WSL 2. Windows and Docker API results matched the 12 reference cases exactly. A one-time monitoring exercise compared 300 predictions across three repeated batches of the same 100 validation records with zero numerical difference. The reported Phase 2–4 verification total is 498/498 checks and reconciliation rows; this does not constitute a commercial model approval or independent performance trials. Final notebook replay, consolidated project verification and GitHub publication remain Phase 5 gates.

## 2. Portfolio-level financial exposure

| KPI | Actual calculated result |
|---|---:|
| Transactions | 15,000 |
| Legitimate transactions | 14,290 |
| Fraud-labelled transactions | 710 |
| Unique customers | 2,198 |
| Fraud prevalence | 4.7333% |
| Total transaction value | ₹58,015,805.54 |
| Legitimate transaction value | ₹54,055,682.43 |
| Fraud-associated value | ₹3,960,123.11 |
| Fraud value share | 6.8259% |
| Mean transaction amount | ₹3,867.72 |
| Mean legitimate amount | ₹3,782.76 |
| Mean fraud-associated amount | ₹5,577.64 |
| Fraud-to-legitimate mean amount ratio | 1.4745x |

Fraud accounts for a larger share of transaction value than of transaction volume. The mean fraud-associated amount is approximately 47.45% higher than the mean legitimate amount. This motivates explicit financial-exposure reporting in addition to conventional classification metrics; it does not establish that transaction size causes fraud.

| Chronological partition | Records | Fraud labels | Prevalence | Use |
|---|---:|---:|---:|---|
| Train | 10,500 | 506 | 4.8190% | Feature analysis, fitting |
| Validation | 2,250 | 99 | 4.4000% | Candidate and threshold selection |
| Test | 2,250 | 105 | 4.6667% | Frozen-policy evaluation |

Training ends on 30 July 2026, validation ends on 13 September 2026, and the test period runs from 13 September 07:57:46 to 27 October 23:52:26. Transaction IDs are unique and partitions are chronologically ordered and disjoint. Full-dataset KPIs are descriptive; model-facing exploration and fitting used the training population. Shared customers across time may occur; the split is temporal, not a customer-disjoint generalization test.

## 3. Training-population risk investigation

Baseline training fraud prevalence is 506 / 10,500 = 4.8190%. Risk lift is segment prevalence divided by this baseline. The analysis covers 37 eligible segments across 11 dimensions with a minimum segment volume of 100.

| Segment | Transactions | Fraud cases | Fraud rate | Risk lift | Fraud-associated value |
|---|---:|---:|---:|---:|---:|
| Location mismatch | 574 | 64 | 11.1498% | 2.3137x | ₹340,524.22 |
| Amount at least 4x historical average | 610 | 62 | 10.1639% | 2.1091x | ₹914,349.54 |
| At least two failed attempts | 363 | 36 | 9.9174% | 2.0579x | ₹187,163.47 |
| New device | 1,245 | 111 | 8.9157% | 1.8501x | ₹568,956.39 |
| At least eight recent transactions | 775 | 66 | 8.5161% | 1.7672x | ₹344,334.04 |
| Transaction amount ₹10,000+ | 914 | 73 | 7.9869% | 1.6574x | ₹1,527,505.52 |
| International transaction | 942 | 65 | 6.9002% | 1.4319x | ₹235,342.36 |

Location mismatch has the highest observed segment prevalence. Amounts of ₹10,000 or more contribute substantial fraud-associated value (57.18% of the ₹2,671,444.69 training fraud-associated value). Segments across different dimensions can overlap and must not be added together. These are descriptive associations on synthetic data, not causal or independently validated fraud rules.

April has the highest monthly training prevalence (5.6017%); February has the lowest (4.0690%). July is a partial training month. Hour 01 has 37 fraud cases among 436 transactions (8.4862%, 1.7610x lift), followed by hour 04 (30/438; 6.8493%). Time patterns should be validated on a new population before operational use. The training-only location-mismatch diagnostic detects 64/506 cases (12.65% recall) with 574 reviews (5.47% of training records) and 510 false alerts; it is not an independent benchmark against the final test policy.

## 4. Model selection and operating decision

The pipeline accepts 12 raw inputs, engineers 14 features and produces 46 encoded inputs. Training-only preprocessing avoids fitting encoders/scalers on validation or test data. Logistic Regression uses balanced class weights; XGBoost compares unweighted and weighted configurations with a positive-class weight of 9,994/506 = 19.750988. Isolation Forest learns without fraud labels and is retained as an anomaly comparator rather than the primary classifier. Its anomaly score is not a calibrated fraud probability.

| Candidate | Validation AP | ROC-AUC | Reviews at optimized feasible point | TP | FP | FN | Scenario cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Weighted XGBoost | 0.1460 | 0.7028 | 178 | 29 | 149 | 70 | ₹78,900 |
| Unweighted XGBoost | 0.1279 | 0.7184 | 178 | 28 | 150 | 71 | ₹79,900 |
| Balanced Logistic Regression | 0.1135 | 0.6782 | 179 | 25 | 154 | 74 | ₹82,950 |
| Isolation Forest | 0.1067 | 0.6225 | 179 | 20 | 159 | 79 | ₹87,950 |
| Constant-prior baseline | 0.0440 | 0.5000 | 0 | 0 | 0 | 99 | ₹99,000 |

AP is the primary ranking metric because fraud is rare. The selected policy minimizes the illustrative cost among eligible supervised candidates and validation score boundaries with no more than 180 reviews. Equal scores are not arbitrarily split at a threshold. The unweighted XGBoost model has the highest ROC-AUC, but the weighted candidate has the highest AP and the best feasible base-scenario cost. The margin over the next candidate is only ₹1,000 and one detected fraud case; it is not evidence of statistically established superiority.

| Weighted XGBoost validation KPI | Default threshold 0.50 | Frozen threshold |
|---|---:|---:|
| Reviews | 581 | 178 |
| Review rate | 25.82% | 7.91% |
| Fraud detected | 47 | 29 |
| False positives | 534 | 149 |
| Fraud missed | 52 | 70 |
| Precision | 8.09% | 16.29% |
| Recall | 47.47% | 29.29% |
| Fraud-associated value flagged | ₹385,494.31 | ₹280,512.39 |
| Scenario cost | ₹81,050 | ₹78,900 |

Threshold optimization reduces reviews by 403/581 = 69.36% and false positives by 385/534 = 72.10%. The reduction in workload comes with lower recall and value capture. Under the alternative missed-case costs of ₹500 and ₹2,000, the same candidate remains the best among those considered; the lower-cost scenario has a slightly different optimal threshold (rounded 0.6308) and a ₹300 lower cost than the frozen policy. The base policy remains unchanged.

## 5. Independent held-out evaluation

| Actual class / model decision | No review flag | Flag for human review |
|---|---:|---:|
| Legitimate | 1,996 (TN) | 149 (FP) |
| Fraud-labelled | 78 (FN) | 27 (TP) |

| Metric | Calculation or value | Business meaning |
|---|---|---|
| Fraud prevalence | 105 / 2,250 = 4.6667% | Population fraud concentration |
| Precision | 27 / 176 = 15.3409% | Fraud concentration among reviews |
| Recall | 27 / 105 = 25.7143% | Fraction of fraud cases flagged |
| False-positive rate | 149 / 2,145 = 6.9464% | Legitimate transactions flagged |
| False-negative rate | 78 / 105 = 74.2857% | Fraud cases missed |
| Specificity | 1,996 / 2,145 = 93.0536% | Legitimate transactions not flagged |
| Accuracy | (1,996 + 27) / 2,250 = 89.9111% | Overall correct classifications |
| Balanced accuracy | (25.7143% + 93.0536%) / 2 = 59.3840% | Equal-weight class performance |
| F1 | 54 / (54 + 149 + 78) = 0.1922 | Precision–recall balance |
| F2 | 135 / (135 + 149 + 312) = 0.2265 | Recall-weighted balance |
| Average Precision | 0.1239 (rounded) | Ranking performance |
| ROC-AUC | 0.6978 (rounded) | Ranking discrimination |
| No-skill AP | 105 / 2,250 = 0.046667 | Constant-score benchmark |
| AP multiplier | 2.6554x (reported full-precision calculation) | Ranking lift over no-skill |
| Review lift | (27/176) / (105/2250) = 3.2873x | Review queue concentration |
| Review rate | 176 / 2,250 = 7.8222% | Investigator workload |

The always-legitimate classifier would have 95.3333% accuracy and zero recall. Accuracy alone therefore gives a misleading impression of usefulness. The selected policy flags approximately one in four fraud cases while using less than 8% of total transaction volume for investigation. Conversely, 149/176 = 84.66% of review alerts are legitimate, emphasizing the need for human review rather than automatic punitive action.

| KPI | Validation | Independent test | Difference |
|---|---:|---:|---:|
| AP | 0.1460 | 0.1239 | -0.0221 |
| ROC-AUC | 0.7028 | 0.6978 | -0.0050 |
| Precision | 16.29% | 15.34% | -0.95 pp |
| Recall | 29.29% | 25.71% | -3.58 pp |
| Review workload | 178 | 176 | -2 |
| Fraud value capture | 46.51% | 33.63% | -12.88 pp |

The ranking and review workload are relatively stable, but recall and monetary coverage are weaker on the held-out period. AP decreases by about 15.1% relative to validation (rounded values). The test is not used to change the threshold. No uncertainty interval or formal model-difference significance test has been established; observed differences should be interpreted accordingly.

## 6. Financial and operational decision analysis

| Exposure measure | Independent test |
|---|---:|
| Fraud-associated transaction value | ₹685,615.78 |
| Flagged fraud-associated value | ₹230,590.63 |
| Missed fraud-associated value | ₹455,025.15 |
| Value capture | 33.6326% |
| Maximum review workload | 180 |
| Actual reviews | 176 |
| Headroom | 4 reviews |
| Capacity utilization | 97.7778% |
| Investigation effort at five minutes/review | 880 minutes = 14.67 staff-hours |

Scenario cost = ₹50 × (TP + FP) + ₹1,000 × FN = ₹50 × 176 + ₹1,000 × 78 = ₹86,800. No-review scenario = ₹1,000 × 105 = ₹105,000. Difference = ₹18,200, or 17.3333%. This simplified scenario assumes no equivalent residual cost for correctly flagged cases. Actual losses depend on intervention efficacy, settlements, recoveries, chargebacks, investigation costs and other factors; flagged value is not money saved.

| Missed-case cost | Fixed policy cost | No-review scenario | Illustrative difference |
|---:|---:|---:|---:|
| ₹500 | ₹47,800 | ₹52,500 | ₹4,700 |
| ₹1,000 | ₹86,800 | ₹105,000 | ₹18,200 |
| ₹2,000 | ₹164,800 | ₹210,000 | ₹45,200 |

| Planning volume | Expected reviews | Expected TP | Expected FN | Capacity headroom | Staff-hours | Scenario cost | Difference vs no review |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,250 | 176.00 | 27 | 78.00 | 4.00 | 14.67 | ₹86,800.00 | ₹18,200.00 |
| 10,000 | 782.22 | 120 | 346.67 | 17.78 | 65.19 | ₹385,777.78 | ₹80,888.89 |
| 50,000 | 3,911.11 | 600 | 1,733.33 | 88.89 | 325.93 | ₹1,928,888.89 | ₹404,444.44 |
| 100,000 | 7,822.22 | 1,200 | 3,466.67 | 177.78 | 651.85 | ₹3,857,777.78 | ₹808,888.89 |

These are expected quantities under constant historical rates, not forecasts. Fractional cases represent expectations. Capacity scales at 8% of transaction volume in this scenario; a real team may have a fixed staff limit or variable handling times.

## 7. Ranked business problems and management actions

| Priority | Evidence and business problem | Proposed action | Proposed owner |
|---|---|---|---|
| P1 | 78/105 fraud cases missed; ₹455,025.15 associated value. Twelve ₹10k+ misses account for 63.96% of missed value. | Investigate high-value false negatives; develop amount-sensitive loss objectives and additional features using a new validation/test protocol. Retain complementary human controls. | Financial Risk Analytics / Model Risk |
| P2 | 149/176 alerts legitimate; 84.66% of review queue. Purchase transactions generate 80 false positives. | Investigate alert reasons, improve prioritization and assess investigator feedback. Do not equate a risk flag with a confirmed fraud label. | Fraud Operations |
| P3 | 176/180 reviews; four reviews of capacity headroom. | Track daily review counts, queue age and escalation capacity. Define a documented overflow policy; do not silently retune the threshold. | Risk Operations Lead |
| P4 | Test value capture drops 12.88 pp from validation; known-device misses account for ₹410,049.30. | Collect mature outcome labels, validate drift and investigate known-device risk and purchase patterns in a new development cycle. | Model Risk / Data Science |
| P5 | Exact deployment parity today does not establish future compatibility or availability. | Maintain checksums, pinned dependencies, model lineage and regression tests; validate upgrades and perform load and security testing before broader deployment. | MLOps / Platform Engineering |

### High-value error detail

| Amount band | Fraud cases | Missed cases | Missed associated value | Recall |
|---|---:|---:|---:|---:|
| Below ₹1,000 | 30 | 22 | ₹12,530.22 | 26.67% |
| ₹1,000 to below ₹5,000 | 43 | 35 | ₹90,215.59 | 18.60% |
| ₹5,000 to below ₹10,000 | 13 | 9 | ₹61,257.34 | 30.77% |
| ₹10,000+ | 19 | 12 | ₹291,022.00 | 36.84% |

The largest single missed transaction is T014042 (synthetic ID), ₹77,597.62, mobile/electronics, with rounded risk score 0.6123 against the frozen 0.6168869137763977 threshold. The three largest missed values total ₹168,782.66 (37.09% of total missed value). These observations motivate a future amount-aware objective, not retrospective test tuning.

Purchases account for 48 missed cases and ₹352,855.36 (77.55% of missed value). Mobile transactions account for 39 missed cases and ₹237,863.96 (52.27%). Known devices account for 59 misses and ₹410,049.30 (90.12%), demonstrating that known-device status is not a guarantee of legitimacy. These dimensions overlap; exposures cannot be added together. Bill-payment recall (3/9) and electronics recall (3/9) have limited positive-case evidence. September and October are partial observation periods, not comparable full-month counts.

### Proposed success tracking

| KPI | Current test result | Proposed future objective | Cadence / owner |
|---|---:|---|---|
| Recall | 25.71% | Improve toward 35% under the agreed capacity | Mature labels / Model Risk |
| Precision | 15.34% | Improve toward 20% | Mature labels / Fraud Operations |
| Fraud value capture | 33.63% | Improve toward 45% | Mature labels / Financial Risk |
| Review rate | 7.82% | Remain within agreed 8% capacity | Daily / Risk Operations |
| False-positive rate | 6.95% | Reduce without unacceptable missed fraud | Mature labels / Model Risk |
| Missed value | ₹455,025.15 on 2,250 test records | Reduce comparable-population missed value share | Mature labels / Financial Risk |
| API health and parity | Passed local checks; maximum difference 0.0 | All required release tests pass; identical decisions | Each release / MLOps |

Targets are proposed stretch objectives, not validated commitments. Increasing recall and precision simultaneously at a fixed workload requires improved ranking performance; threshold adjustments alone may trade one metric against another. Set actual operational SLAs only after representative load and business testing.

## 8. Technical deployment and monitoring evidence

| Component | Reported verified result |
|---|---|
| Windows environment | Python 3.13.16; 172 locked packages; 12/12 functional checks |
| Linux runtime | 25 pinned dependencies; xgboost-cpu 3.4.1 |
| MLflow | Seven finished runs; five candidate runs plus selection and held-out evaluation |
| Frozen model | 38,070-byte Joblib pipeline; 12 reference cases |
| Fresh process | Exact single and batch prediction parity |
| API schema / service QA | 24/24 and 24/24 |
| pytest | 27 passed in 6.62 s; 37 non-blocking warnings |
| Windows HTTP QA | 18/18 |
| Docker HTTP QA | 18/18 (repeated successfully) |
| Docker image | Linux AMD64; 699,375,751 bytes; non-root user |
| Container | Healthy; 1 GiB memory limit and 2 CPU limit |
| Observed resource snapshot | 149.4 MiB memory (14.59%); CPU 0.34% |
| Monitoring | 300/300 score and decision comparisons passed; 0/3 request failures |
| Final Phase 4 QA | 23/23; consolidated 134/134 |
| Azure | Not attempted; zero-cost eligibility not verified |

| Local HTTP latency | Windows | Docker (latest repeat) |
|---|---:|---:|
| Median single request | 34.32 ms | 63.55 ms |
| Maximum single request | 165.98 ms | 266.42 ms |
| 12-record batch | 55.22 ms | 66.89 ms |
| Effective batch rate | 217.31 records/s | 179.40 records/s |
| Score max absolute difference | 0.0 | 0.0 |

The initial Docker execution measured 58.05/202.31/56.67 ms (median single/max single/batch), illustrating normal benchmark variability. These sequential measurements are not sustained throughput, peak-memory or SLA tests. The current canonical latency CSV uses the latest Docker repeat. The monitoring experiment used three repeated 100-record validation batches (292.55, 28.99 and 78.49 ms), with identical score and decision output. Full cached validation and test review rates were 7.9111% and 7.8222%; their mean scores were 0.414582 and 0.413638. The 100-record sample had seven review flags in both saved and deployed scores. This is a one-time replay, not live production monitoring or proof of absence of drift.

Known maintenance items: Starlette TestClient HTTPX deprecation, pandas `dayofweek` deprecation and deprecated `float_precision` argument in historical code. The frozen preprocessing and dependencies were retained to protect reproducibility. The corrected Phase 4 score decoder recovered the original validation fingerprint exactly by restoring float32 precision before promotion to float64. Future upgrades require regression and parity checks.

## 9. Governance, limitations and release lineage

- All transactions and labels are synthetic. No real customer outcomes, production losses, compliance certification or live banking efficacy are established.
- Scores from the weighted classifier are not calibrated probabilities. A no-review flag is not proof that a transaction is safe. Fraud labels in this project are simulated historical outcomes; a review flag is not a confirmed fraud case.
- The 8% review constraint is hypothetical and satisfied on this sample only. A fixed threshold cannot enforce future capacity. The cost model uses constant missed-case cost and assumes successful intervention for flagged fraud.
- Before any commercial deployment: validate representative consented and governed data, label quality and delay, feature availability at decision time, calibration, privacy/security, fairness, resilience, authentication, rate limiting, incident response and applicable regulatory obligations. Evaluate with fresh independent data and obtain appropriate risk-management approval.
- Local Docker and API verification does not imply a public cloud or production deployment. A sustained load test and independent external validation were not performed.

| Release identifier | Value |
|---|---|
| Model | `xgb_weighted`, version `1.0.0` |
| Exact threshold / comparator | `0.6168869137763977`, `>=` |
| Training MLflow run | `448013e247274a3fad18d777a33e6bfe` |
| Selection MLflow run | `030b33d0c1b0495e90b40022276657f5` |
| Held-out MLflow run | `2ef764e9e6fa4ee3996eafdd388fde63` |
| Model SHA-256 | `956c2eeb8a43f56d76689119c6e2658b9d6a206d813ed456714e5254233dbb30` |
| Dataset SHA-256 | `bcf416b83741e958c7cadfb0459621e5b2d30f52183fc6d8f09c124c4ff458a8` |
| Docker image ID | `sha256:801e54712f43328bc2f559ba3dc00786b81f0fb962ea12c566a5e6fd8366e6b0` |

### Supporting project evidence

- [Validation leaderboard](validation_model_leaderboard.csv), [threshold optima](validation_threshold_optima.csv), [cost sensitivity](validation_cost_sensitivity.csv)
- [Held-out metrics](heldout_test_metrics.csv), [error segments](heldout_error_segments.csv), [high-value missed cases](heldout_high_value_missed.csv)
- [Financial scenarios](financial_scenarios.csv), [monitoring score summary](monitoring_score_summary.csv), [latency comparison](deployment_latency_comparison.csv)
- [Frozen selection](../selection_freeze.json), [held-out receipt](../heldout_prediction_receipt.json), [release metadata](../../models/model_metadata.json), [final Phase 4 QA](../phase4_final_qa.json), [pytest results](../pytest_report.xml)
- [PR comparison](../figures/10_validation_pr_comparison.png), [capacity/cost trade-off](../figures/11_validation_capacity_cost.png), [held-out confusion matrix](../figures/12_heldout_confusion_matrix.png), [held-out PR curve](../figures/13_heldout_precision_recall.png), [fraud value by band](../figures/14_heldout_fraud_value_by_band.png), [monitoring score distribution](../figures/15_monitoring_score_distribution.png)
- [Monitoring plan](../../docs/monitoring_plan.md), [environment setup](../../docs/environment_setup.md)

This report uses the actual execution results reported during project development, with displayed ranking metrics rounded where only rounded values are available. Final reconciliation against the canonical local artifacts, clean notebook replay and GitHub publication are separate Phase 5 acceptance gates.

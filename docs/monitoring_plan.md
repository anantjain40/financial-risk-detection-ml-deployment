# Monitoring plan — local prototype

This is a one-time monitoring demonstration, not continuous production monitoring.

| Signal | Proposed cadence | Proposed response |
|---|---|---|
| Health and model identity | Startup and periodic | Investigate unavailable or mismatched release; stop serving if invalid |
| Latency and HTTP errors | Daily aggregate | Investigate persistent increases; set SLA only after load testing |
| Score and feature distributions | Weekly | Compare representative current data to reference distributions; investigate drift |
| Review workload | Daily | Investigate sustained rates above 8%; do not silently change threshold |
| Labelled fraud recall, AP and precision | When reliable labels mature | Evaluate with delayed outcomes, compare with historical performance |
| Monetary exposure and missed high-value fraud | When labels mature | Prioritize amount-sensitive analysis in a new development cycle |
| Training-serving skew | Each release | Replay frozen reference cases and check feature/score parity |

Data drift means a change in input distributions; prediction drift means a change in score distributions; concept drift means a change in the relationship between inputs and outcomes. Distribution change alone does not prove concept drift. The current demonstration uses a random validation sample for API replay and cached historical validation/test scores for retrospective comparison, not real incoming production traffic. The three successful batch requests are not a load test or estimate of real production error rate. A fixed threshold does not guarantee an 8% live review rate. Real fraud outcomes may be delayed and incomplete; review decisions are not fraud labels. Monitoring is proposed, not scheduled.

Operational projections assume unchanged held-out rates, 5 minutes/review, INR 50/review, INR 1,000/missed case and no equivalent residual cost for correctly flagged fraud. They are illustrative, not actual savings or forecasts. No cloud deployment was attempted; zero-cost eligibility was not established.

Known maintenance items: Starlette TestClient HTTPX deprecation and pandas dayofweek deprecation; preserve frozen versions and code until a separately verified upgrade.

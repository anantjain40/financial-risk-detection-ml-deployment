# Business requirements — Financial Risk Intelligence Engine
**Sponsor:** Fictional digital payments company | **Scope:** Educational prototype

**Problem:** Manual review and basic rules can miss suspicious transactions or overload reviewers with legitimate activity. Management needs reproducible risk ranking and a reusable prediction service.

**Stakeholders:** Risk operations, fraud analysts, product management, ML engineering, IT and governance.

**Objectives and questions:** Measure fraud prevalence and transaction value by segment; compare supervised risk classifiers and unsupervised anomaly ranking; quantify missed fraud, false alerts, review workload and scenario costs; choose a validation-based threshold and communicate uncertainty.

**Data:** One synthetic CSV, approximately 15,000 transactions; pseudonymous identifiers, timestamp, amount, transaction context, pre-transaction history and simulated binary fraud label. No private banking data. Chronological splits and training-only preprocessing.

**Functional requirements:** Logistic Regression and XGBoost classification; Isolation Forest anomaly comparator; MLflow parameters, metrics and artifacts; shared serialized preprocessing/model and threshold; FastAPI health, metadata and prediction endpoints, validated requests and automated tests. Dockerized local inference where supported; Azure only with verified zero-cost protection.

**Business acceptance:** Evidence-backed ranking and threshold decision, review-capacity and cost scenarios, quantified error analysis, prioritized recommendations. No arbitrary accuracy target. Model flags recommend human review, not automated blocking; risk scores and fraud-associated amounts do not prove fraud or prevented loss.

**Technical acceptance:** Phase 1 dependency and runtime preflight, dataset hash, non-overlapping chronological splits, frozen model selection before held-out testing, prediction parity, passing applicable automated QA, clean notebook restart/run-all, reproducible README and verified GitHub publication. Document any conditional deployment blocker.

**Constraints:** Five phases, 10–14 hours target, ₹0 technology budget, CPU-only. Synthetic outcomes cannot establish real-world performance; review costs and capacities are assumptions.

# Architecture

```mermaid
flowchart LR
  subgraph offline["Offline pipeline (cli build / benchmark)"]
    SIM["Bank simulator<br/>UPI + cards"] --> CLEAN["Validation<br/>and quarantine"]
    CLEAN --> FE["Feature engine<br/>46 causal features"]
    FE --> TRAIN["Training<br/>6 models, time splits"]
    PUB["ULB / PaySim"] --> TRAIN
    TRAIN --> REP["reports/*.json<br/>EVALUATION_REPORT.md"]
    TRAIN --> ART["champion.joblib<br/>engine.joblib"]
    TRAIN --> DB[("SQLite<br/>transactions, reviews")]
  end
  subgraph online["FastAPI service"]
    SVC["FraudService"] --> SHAP["SHAP explainer"]
    SVC --> PAT["Pattern rules"]
    AGENT["Investigation agent"] --> TOOLS["6 read-only tools"] --> SVC
    AGENT --> CHECK["Grounding check"]
  end
  ART --> SVC
  DB <--> SVC
  REP --> SVC
  AGENT <-. "optional" .-> CLAUDE["Claude API"]
  UI["React dashboard"] <--> |REST /api/v1| SVC
  UI <--> AGENT
```

## Components

| Component | Code | Responsibility |
|---|---|---|
| Simulator | `data/simulator.py` | Labelled UPI and card stream with persistent customers, devices and mule accounts |
| Validation | `data/validation.py` | Type coercion, duplicate removal, quarantine with reasons |
| Public data | `data/public.py` | Download, checksum and leakage-safe loading of ULB and PaySim |
| Feature engine | `features/engine.py` | One streaming class used for both training and live scoring |
| Training | `models/` | Splits, imbalance strategies, candidates, thresholds, calibration, metrics |
| Explanations | `explain/` | SHAP contributions, pattern rules, recommended steps |
| Store | `storage/db.py` | All SQL, parameterised |
| Service | `service.py` | Thread-safe facade: score, explain, investigate |
| Agent | `agent/` | Claude tool loop, rule-based fallback, grounding check |
| API | `api/` | Validation, routing, OpenAPI, dashboard hosting |

## Key decisions

**One feature engine for training and serving.** Each transaction reads past state, then updates it. Look-ahead leakage and
training/serving skew are therefore ruled out by construction, and tests confirm both. The cost is a Python loop, about 15 µs per row.

**The model decides, rules describe.** The model alone sets the probability and the alert. Pattern rules only name the kind of
fraud an alert resembles and list the matching evidence, so an analyst can check them.

**Predictions and confirmed fraud are stored apart.** Scores live on the transaction. Fraud is "confirmed" only by an analyst row
in `reviews`, which is append-only. Simulator ground truth is never written to the database, so neither the API nor the agent can leak it.

**The dashboard shows only held-out data.** Stored scores cover the test window. Earlier transactions are kept as history, unscored.

**The agent cannot act.** Its tools are read-only and validate their arguments. Every lookup is returned with the answer, and any ID or
rupee amount missing from those lookups is flagged. Report facts are always templated from data; the language model can only write the summary,
and an ungrounded summary is discarded.

**The agent loop runs in this service** (Claude Messages API with client-side tools), so the transaction store is never exposed to another host.
The tool results needed to answer a question are sent to the Claude API when a key is configured.

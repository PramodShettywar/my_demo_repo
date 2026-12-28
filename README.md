# FraudShield

A banking fraud detection platform for UPI and card payments. It scores transactions, explains every alert, and helps an analyst investigate.

![Overview dashboard](docs/img/overview.png)

- **Detects** UPI scams, card fraud, card testing, account takeover, mule accounts and unusual behaviour
- **Explains** each alert with a probability, risk band, SHAP drivers, matching patterns and next steps
- **Investigates** through an assistant that shows the evidence behind each answer
- **Separates** model predictions from fraud confirmed by an analyst

Author: Pramod Shettywar

## Results

Measured on later, held-out time periods. Full detail is in the [evaluation report](docs/EVALUATION_REPORT.md).

| Dataset | Selected model | PR-AUC | Recall | Precision | False-positive rate |
|---|---|--:|--:|--:|--:|
| Platform (simulated UPI and card) | LightGBM | 0.866 | 82.3% | 77.8% | 0.148% |
| ULB credit card (real) | LightGBM | 0.792 | 73.0% | 83.1% | 0.019% |
| PaySim (public simulation) | XGBoost | 0.603 | 36.6% | 91.8% | 0.011% |

- The first row is the deployed model. Its data is simulated, so read it as a demonstration, not a forecast.
- ULB is real card data and the best evidence that the method transfers.
- On PaySim the giveaway payer balance is withheld. Fraud also becomes six times more common in the test period, which leaves the alert threshold too cautious and recall low.
- Authorised UPI scams are the hardest type: 47% are caught, against 84% to 100% for the others.

## Quick start

You need Python 3.12 or later and Node 22 or later.

```bash
# Install dependencies, train the model, build the database and the dashboard
make bootstrap

# Serve the API and dashboard at http://127.0.0.1:8000
make serve
```

Or with Docker:

```bash
# Build and start; the first start trains the model (about 2 minutes)
docker compose up --build
```

### Turn on the language model (optional)

Without a key the assistant answers a fixed set of questions with rules, and the dashboard says so. With one, Claude investigates using the same lookups.

```bash
# Provide a key, then start the server
export ANTHROPIC_API_KEY=your-key
make serve
```

With a key set, the lookups needed to answer each question are sent to the Claude API. Here that is simulated data only. The default model,
Claude Opus 5.6, requires 30-day data retention; choose another with `FRAUDSHIELD_LLM_MODEL`.

## Five-minute demo

1. **Overview:** check alert volume, then open the first alert under *Review first*.
2. **Investigation:** read the drivers and patterns, ask *Show related transactions*, generate the report, then record a decision.
3. **Score a payment:** try *Everyday grocery payment*, then *Account takeover*.
4. **Model performance:** compare the six models, then switch the dataset to ULB.

![Investigation page](docs/img/investigation.png)

![Model performance](docs/img/models.png)

## Technology

| Layer | Tools |
|---|---|
| Data and features | Pandas, NumPy, a streaming feature engine |
| Models | scikit-learn, LightGBM, XGBoost, imbalanced-learn, SHAP |
| Backend | FastAPI, Pydantic, SQLite |
| Assistant | Claude API with tool use, plus a rule-based fallback |
| Frontend | React, TypeScript, Vite, Recharts |
| Delivery | Docker, pytest, Ruff |

## Project layout

```text
src/fraudshield/
  data/        simulator, validation, public datasets
  features/    streaming feature engine (training and serving)
  models/      candidates, training protocol, metrics, report
  explain/     SHAP, fraud patterns, recommendations
  agent/       tools, Claude loop, rule-based fallback, grounding check
  storage/     SQLite store
  api/         FastAPI routes and schemas
frontend/      React dashboard
tests/         unit, API, data, model, agent and full-build tests
reports/       measured metrics (JSON)
docs/          architecture, API, datasets, training, evaluation
```

## Tests

```bash
# Lint and run every test (under a minute)
make test
```

Tests cover data validation, feature correctness, leakage (future changes, labels, shuffled labels), training and serving parity, reproducibility,
model quality, SHAP additivity, API edge cases and the agent. The language model is replaced by a scripted client.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [API](docs/API.md), with interactive docs at `/api/docs`
- [Datasets](docs/DATASETS.md)
- [Model training](docs/MODEL_TRAINING.md)
- [Evaluation report](docs/EVALUATION_REPORT.md)
- [Development log](DEVELOPMENT_LOG.md)

## Known limitations

- **Simulated operating data.** The simulator's fraud patterns were written by the author of the features, so results are optimistic. No fraud is simulated on in-store card or UPI merchant payments, and balances are sampled, not kept as a ledger.
- **No authentication or roles.** The server listens on localhost only. Add access control before exposing it.
- **One process.** Behavioural state is held in memory and SQLite has a single writer. Transactions must arrive in time order.
- **The Claude integration has only been tested against a scripted client**, not the live API.
- **The grounding check** covers IDs and rupee amounts, not reasoning.
- **No drift monitoring or retraining.** Analyst decisions are stored but not fed back into training.

## Future improvements

- Graph features across accounts and devices for mule rings
- Retraining from analyst decisions, with drift monitoring
- Cost-based thresholds by channel, and customer confirmation for suspected scams
- PostgreSQL, a stream consumer and a shared feature store for scale
- Authentication, roles and an audit log

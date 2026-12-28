# API

Base path `/api/v1`. Interactive documentation is at `/api/docs`, and the OpenAPI schema at `/api/openapi.json`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Readiness, model version, alert threshold, agent mode |
| GET | `/overview` | Headline counts for the monitored window |
| GET | `/trends` | Daily, hourly, type, pattern and score-distribution aggregates |
| GET | `/models` | Evaluation report of every dataset that has been run |
| GET | `/transactions` | Filter by `risk` (repeatable), `channel`, `pattern`, `status`, `q`, `min_amount`, `max_amount`, `start`, `end`, `alerts_only`; `sort`, `order`, `limit` (max 200), `offset` |
| GET | `/transactions/{id}` | Transaction, probability, SHAP drivers, patterns, recommendation, reviews |
| GET | `/transactions/{id}/related` | Linked transactions within `hours` (default 72) either side |
| POST | `/transactions/{id}/reviews` | Record `IN_REVIEW`, `CONFIRMED_FRAUD` or `FALSE_POSITIVE` |
| GET | `/accounts/top` | Accounts with most alerts, `role=payer` or `payee` |
| GET | `/accounts/{id}` | Account activity as payer and payee |
| POST | `/predictions` | Score a transaction; `commit: true` also stores it |
| POST | `/predictions/batch` | What-if scoring of up to 200 independent transactions |
| POST | `/agent/ask` | Ask the investigation assistant |
| POST | `/agent/report` | Generate a Markdown investigation report |

## Score a transaction

```bash
# Score a suspected takeover without storing it
curl -s http://127.0.0.1:8000/api/v1/predictions -H 'Content-Type: application/json' -d '{
  "transaction": {"customer_id": "C00042", "channel": "UPI", "txn_type": "P2P", "amount": 45000,
    "beneficiary_id": "X99999", "beneficiary_type": "ACCOUNT", "device_id": "D999999", "city": "Delhi",
    "account_balance": 50000, "failed_logins_24h": 5, "hours_since_credential_reset": 0.4},
  "commit": false}'
```

The response holds `transaction` and `assessment`. The assessment includes `fraud_probability`, `risk`, `is_alert`, `summary`,
`explanation.contributions` (signed SHAP values), `patterns`, `recommendation` and `disclaimer`.

## Ask the assistant

```bash
# Ask why the open transaction was flagged
curl -s http://127.0.0.1:8000/api/v1/agent/ask -H 'Content-Type: application/json' \
  -d '{"question": "Why was this flagged?", "txn_id": "T0416118"}'
```

The response includes `mode` (`llm` or `deterministic`), the `evidence` of every lookup, and `grounding`, which lists any cited ID or
amount that the evidence does not contain.

## Errors

| Status | Meaning |
|---|---|
| 404 | Unknown transaction or account |
| 409 | Timestamp earlier than the latest processed transaction, or more than 7 days ahead of it |
| 422 | Invalid input |
| 503 | Platform not built yet |

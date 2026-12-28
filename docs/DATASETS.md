# Datasets

No real customer banking data is used. Data files are never committed.

| Dataset | Type | Role here |
|---|---|---|
| [ULB Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) | Real, anonymised: 284,807 card transactions, 492 frauds | Benchmark on real data |
| [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) | Public simulation: 6,362,620 mobile money transactions, 8,213 frauds | Benchmark on public data |
| FraudShield simulator | This project: about 428,000 UPI and card transactions, 0.7% fraud | Trains the deployed model and fills the dashboard |

## Why a simulator as well

The deployed product needs device, velocity, customer-history and mule features. ULB exposes only anonymous PCA components with no customer
key. In PaySim nearly every payer appears once, so there is no behaviour to learn. The simulator provides persistent customers, devices and accounts.

It covers five fraud types: UPI scams, card-not-present fraud, card testing, account takeover and mule forwarding. To avoid a toy problem it
adds legitimate look-alikes (new phones, travel, big purchases, PIN resets, collector accounts), changes fraud tactics in the test period, leaves
3% of fraud unreported and injects feed defects.

## Download

```bash
# ULB: 144 MB, checksum verified, no account needed
python -m fraudshield.cli download ulb

# PaySim: 471 MB once extracted, from Kaggle's public endpoint
python -m fraudshield.cli download paysim
```

If a download is blocked, fetch the file from its page above and save it as:

- `data/raw/creditcard/creditcard.csv`
- `data/raw/paysim/paysim.csv`

## Leakage precautions

- **ULB:** 1,081 exact duplicates are removed before splitting.
- **PaySim:** `newbalanceOrig`, `newbalanceDest` and `isFlaggedFraud` are dropped because they reveal the label. The payer's balance is dropped because fraud is scripted to empty the account: the rule `amount == oldbalanceOrg` alone finds 97.8% of fraud with no false alerts. Payee history uses strictly earlier hours.
- **Simulator:** labels never reach the feature engine or the database.

## Citations

- Dal Pozzolo, Caelen, Johnson, Bontempi. *Calibrating Probability with Undersampling for Unbalanced Classification.* IEEE CIDM, 2015.
- Lopez-Rojas, Elmir, Axelsson. *PaySim: A financial mobile money simulator for fraud detection.* EMSS, 2016.

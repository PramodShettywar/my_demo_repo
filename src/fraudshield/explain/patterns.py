"""Transparent fraud-pattern indicators.

These rules do NOT decide whether an alert is raised - the model does. They describe *which kind*
of known pattern the observed facts resemble, and every indicator lists the evidence it matched.
"""

from collections.abc import Mapping

PATTERNS = {
    "mule_activity": "Possible mule account activity",
    "account_takeover": "Account takeover indicators",
    "card_testing": "Card testing / suspicious velocity",
    "card_fraud": "Card-not-present fraud indicators",
    "upi_scam": "Possible UPI payment scam",
    "unusual_behaviour": "Unusual transaction behaviour",
}

ACTIONS = {
    "mule_activity": [
        "Trace the inbound credits and contact the sending customers",
        "Place a temporary debit hold on the account under the bank's mule-account policy",
        "Review KYC documents and the account-opening trail; assess suspicious-transaction reporting",
    ],
    "account_takeover": [
        "Block the session and the new device, then force credential reset",
        "Call the customer on the registered number (not one supplied during this session)",
        "Attempt recall of recent transfers to newly added payees",
    ],
    "card_testing": [
        "Block e-commerce use of the card and reissue it",
        "Check the same device and merchants for other affected cards",
    ],
    "card_fraud": [
        "Verify the purchase with the cardholder; block the card if it is denied",
        "Review the device and merchant for other affected customers",
    ],
    "upi_scam": [
        "Call the customer: ask who the payee is and whether anyone instructed the payment",
        "Contact the beneficiary bank to request a hold on the funds",
        "Check other senders to the same payee",
    ],
    "unusual_behaviour": [
        "Compare with the customer's history and verify the payment with the customer",
    ],
}
PRIORITY = {
    "CRITICAL": "Hold the payment and investigate immediately",
    "HIGH": "Hold for step-up authentication and same-day analyst review",
    "MEDIUM": "Queue for analyst review; do not block on the score alone",
    "LOW": "No action; continue monitoring",
}


def match_patterns(f: Mapping[str, float]) -> list[dict]:
    """Score each pattern from observed features. Strongest first; empty when nothing matches."""
    found: dict[str, list[tuple[float, str]]] = {k: [] for k in PATTERNS}

    def hit(pattern: str, condition, weight: float, text: str) -> None:
        if condition:
            found[pattern].append((weight, text))

    transfer = f["is_p2p"] or f["is_collect"]
    new_device = f["is_new_device"] or (f["customer_txn_count"] > 5 and f["device_age_hours"] < 24)

    # Mule: money in from others, money straight out.
    if f["payer_in_count_24h"] and (transfer or f["is_atm"]):
        hit("mule_activity", 0.6 <= f["payer_pass_through"] <= 1.3, .35,
            f"{f['payer_pass_through']:.0%} of the last 24 hours' inflow leaves with this payment")
        hit("mule_activity", f["payer_mins_since_inflow"] < 240, .3,
            f"funds were received only {f['payer_mins_since_inflow']:.0f} minutes earlier")
        hit("mule_activity", f["is_new_payee"], .1, "the onward payee is new")
        hit("mule_activity", f["account_age_days"] < 700, .1, f"account is {f['account_age_days']:.0f} days old")
    # Takeover: device or credential change, then transfers.
    if transfer:
        hit("account_takeover", new_device, .4, "device is new for this customer")
        hit("account_takeover", f["failed_logins_24h"] >= 2, .25,
            f"{f['failed_logins_24h']:.0f} failed logins in 24 hours")
        hit("account_takeover", f["hours_since_reset"] < 24, .25,
            f"credentials were reset {f['hours_since_reset']:.1f} hours earlier")
        hit("account_takeover", f["amount_to_balance"] > .4, .15,
            f"payment uses {f['amount_to_balance']:.0%} of the balance")
    # Velocity
    hit("card_testing", f["small_txn_count_1h"] >= 3, .5,
        f"{f['small_txn_count_1h']:.0f} payments under INR 200 in the previous hour")
    hit("card_testing", f["txn_count_10m"] >= 3, .35,
        f"{f['txn_count_10m']:.0f} transactions in the previous 10 minutes")
    hit("card_testing", f["velocity_vs_normal"] >= 4, .15,
        f"activity is {f['velocity_vs_normal']:.1f}x the customer's normal pace")
    # Card not present
    if f["is_ecom"]:
        hit("card_fraud", new_device, .4, "online card payment from a new device")
        hit("card_fraud", f["is_foreign"] or f["is_new_city"], .25, "unfamiliar or overseas location")
        hit("card_fraud", f["amount_zscore"] > 1.5, .2, "amount is well above the customer's norm")
        hit("card_fraud", f["implied_speed_kmh"] > 900, .15, "implied travel speed is not physically plausible")
    # Authorised push-payment scam: right customer, right phone, wrong payee.
    if transfer and not new_device:
        hit("upi_scam", f["is_new_payee"], .3, "first payment to this payee")
        hit("upi_scam", f["amount_zscore"] > 1, .25, "amount is high for this customer")
        hit("upi_scam", f["is_collect"], .15, "initiated by a collect request")
        hit("upi_scam", f["payee_senders_24h"] >= 2 and f["payee_new_sender_ratio_7d"] > .6, .25,
            f"payee received money from {f['payee_senders_24h']:.0f} different senders in 24 hours")
        hit("upi_scam", f["payee_known_days"] < 2, .15, "payee account has only just appeared")
    # Generic
    hit("unusual_behaviour", f["amount_zscore"] > 2.5, .3, "amount is far outside the customer's norm")
    hit("unusual_behaviour", f["is_night"] and f["hour_rarity"] > .9, .15, "unusual hour for this customer")
    hit("unusual_behaviour", f["velocity_vs_normal"] >= 4, .15, "activity well above the customer's normal pace")

    out = [{"pattern": k, "label": PATTERNS[k], "strength": round(min(sum(w for w, _ in v), 1.0), 2),
            "evidence": [t for _, t in v]} for k, v in found.items() if v]
    out = [p for p in out if p["strength"] >= .3]
    return sorted(out, key=lambda p: -p["strength"])


def recommend(risk: str, patterns: list[dict]) -> dict:
    """Recommended investigation steps. A recommendation only: nothing is executed."""
    if risk == "LOW":
        return {"priority": PRIORITY[risk], "steps": []}
    return {"priority": PRIORITY[risk], "steps": ACTIONS[patterns[0]["pattern"] if patterns else "unusual_behaviour"]}

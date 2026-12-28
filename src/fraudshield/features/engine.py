"""Streaming feature engine.

One stateful class computes features for both offline training and the live API. For every
transaction it first reads *past* state (`compute`) and only afterwards records the transaction
(`update`). That ordering gives two guarantees by construction:

  * no look-ahead leakage - a feature can only depend on earlier transactions;
  * no training/serving skew - the same code path produces both.

Labels are never passed in, so no feature can encode past or present fraud outcomes.
"""

import math
from collections import defaultdict, deque
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from ..data.schema import CITIES, FOREIGN_CITIES

HOUR = 3600.0
DAY = 86_400.0
WEEK = 7 * DAY
CAP_HOURS = 720.0  # "a month or more, or never"

# name -> plain-English description (drives the UI, SHAP explanations and docs)
FEATURES: dict[str, str] = {
    # Amount
    "log_amount": "Transaction amount (log scale)",
    "amount_to_balance": "Share of the available balance being spent",
    "amount_zscore": "How unusual the amount is for this customer",
    "amount_vs_max": "Amount relative to the customer's previous largest payment",
    "is_round_amount": "Round-number amount",
    "balance_missing": "Balance not supplied by the source system",
    # Time
    "hour_of_day": "Hour of day",
    "is_night": "Made between midnight and 5 am",
    "hour_rarity": "How rarely this customer transacts at this hour",
    # Channel
    "is_upi": "UPI payment",
    "is_p2p": "Person-to-person transfer",
    "is_collect": "UPI collect (pull) request",
    "is_ecom": "Online card payment",
    "is_atm": "ATM withdrawal",
    # Velocity
    "mins_since_last": "Minutes since the customer's previous transaction",
    "txn_count_10m": "Customer transactions in the previous 10 minutes",
    "txn_count_1h": "Customer transactions in the previous hour",
    "txn_count_24h": "Customer transactions in the previous 24 hours",
    "small_txn_count_1h": "Payments under INR 200 in the previous hour",
    "amount_sum_1h": "Amount spent in the previous hour",
    "amount_sum_24h": "Amount spent in the previous 24 hours",
    "velocity_vs_normal": "Last-24-hour activity relative to the customer's normal pace",
    "distinct_payees_24h": "Different payees in the previous 24 hours",
    # Customer behaviour
    "customer_txn_count": "Length of the customer's transaction history",
    "is_new_payee": "First payment to this payee",
    "payee_prior_count": "Earlier payments to this payee",
    "new_payees_24h": "New payees added in the previous 24 hours",
    "account_age_days": "Age of the customer's account in days",
    # Device, location and credentials
    "is_new_device": "Device not seen before for this customer",
    "device_age_hours": "Hours since this device was first used by the customer",
    "device_customer_count": "Other customers seen on this device",
    "is_new_city": "City not seen before for this customer",
    "is_foreign": "Transaction located overseas",
    "distance_km": "Distance from the customer's previous transaction (km)",
    "implied_speed_kmh": "Travel speed implied since the previous transaction (km/h)",
    "failed_logins_24h": "Failed logins in the previous 24 hours",
    "hours_since_reset": "Hours since the last PIN or password reset",
    # Receiving account (mule indicators for the payee)
    "payee_is_merchant": "Payee is a registered merchant",
    "payee_known_days": "Days since the payee was first seen by the bank",
    "payee_in_count_24h": "Payments received by the payee in the previous 24 hours",
    "payee_senders_24h": "Different senders paying this payee in the previous 24 hours",
    "payee_new_sender_ratio_7d": "Share of the payee's 7-day senders who paid only once",
    # Paying account as a receiver (mule indicators for the payer)
    "payer_in_count_24h": "Payments received by the payer in the previous 24 hours",
    "payer_in_amount_24h": "Amount received by the payer in the previous 24 hours",
    "payer_mins_since_inflow": "Minutes since the payer last received money",
    "payer_pass_through": "Share of 24-hour inflows leaving with this payment",
}
FEATURE_NAMES = list(FEATURES)


def _km(a: str, b: str) -> float:
    """Great-circle distance between two known cities."""
    if a == b or a not in CITIES or b not in CITIES:
        return 0.0
    (la1, lo1), (la2, lo2) = CITIES[a], CITIES[b]
    p1, p2 = math.radians(la1), math.radians(la2)
    h = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2) ** 2)
    return 12_742 * math.asin(math.sqrt(h))


class _Customer:
    """Everything remembered about one customer as a payer."""

    __slots__ = ("recent", "n", "mean", "m2", "max_amount", "hours", "devices", "cities",
                 "payees", "first_ts", "last_ts", "last_city")

    def __init__(self) -> None:
        self.recent: deque = deque()  # (ts, amount, payee, was_new_payee) for the last 24 h
        self.n = 0
        self.mean = 0.0  # Welford running mean/variance of log-amount
        self.m2 = 0.0
        self.max_amount = 0.0
        self.hours = [0] * 24
        self.devices: dict[str, float] = {}
        self.cities: set[str] = set()
        self.payees: dict[str, int] = {}
        self.first_ts = self.last_ts = None
        self.last_city = "UNKNOWN"


class FeatureEngine:
    """Per-customer, per-device and per-account state, updated one transaction at a time."""

    def __init__(self) -> None:
        self.customers: dict[str, _Customer] = {}
        self.inflows: dict[str, deque] = {}  # account -> (ts, amount, sender) for the last 7 d
        self.payee_first_seen: dict[str, float] = {}
        self.device_customers: dict[str, set[str]] = defaultdict(set)
        self.clock = 0.0  # latest timestamp seen

    # ------------------------------------------------------------------ reading
    def compute(self, t: Mapping[str, Any]) -> dict[str, float]:
        """Features for `t` using only transactions recorded before it. Does not change state."""
        ts, amount = _epoch(t["timestamp"]), float(t["amount"])
        cust, payee, device, city = t["customer_id"], t["beneficiary_id"], t["device_id"], t["city"]
        c = self.customers.get(cust) or _Customer()
        hour = int(ts % DAY // HOUR)
        la = math.log1p(amount)

        # Velocity windows over the last 24 hours
        n10 = n1 = n24 = small = new24 = 0
        a1 = a24 = 0.0
        payees24 = set()
        for ets, eamt, epayee, enew in reversed(c.recent):
            age = ts - ets
            if age > DAY:
                break
            n24 += 1
            a24 += eamt
            new24 += enew
            payees24.add(epayee)
            if age <= HOUR:
                n1 += 1
                a1 += eamt
                small += eamt < 200
                n10 += age <= 600
        days_active = max((ts - c.first_ts) / DAY, 1.0) if c.first_ts is not None else 1.0
        pace = c.n / days_active

        # Customer amount profile; shrunk towards a broad prior while history is short
        sd = math.sqrt((c.m2 + 5 * 1.0) / (c.n + 5))
        mean = (c.mean * c.n + 6.3 * 5) / (c.n + 5)

        balance = t.get("account_balance")
        no_balance = balance is None or balance != balance
        reset = t.get("hours_since_credential_reset")
        reset = CAP_HOURS if reset is None or reset != reset else min(float(reset), CAP_HOURS)

        known_device = device in c.devices
        known_city = c.last_city != "UNKNOWN" and city != "UNKNOWN"
        km = _km(c.last_city, city) if known_city else 0.0
        gap_h = (ts - c.last_ts) / HOUR if c.last_ts is not None else CAP_HOURS

        # The payee as a receiving account
        merchant = t["beneficiary_type"] == "MERCHANT"
        in24, senders24, once = 0, set(), 0.0
        if not merchant:
            counts: dict[str, int] = {}
            for ets, _, sender in self.inflows.get(payee, ()):
                if ts - ets <= WEEK:
                    counts[sender] = counts.get(sender, 0) + 1
                    if ts - ets <= DAY:
                        in24 += 1
                        senders24.add(sender)
            once = sum(v == 1 for v in counts.values()) / len(counts) if counts else 0.0
        first_seen = self.payee_first_seen.get(payee)

        # The payer as a receiving account
        got_n, got_amt, got_last = 0, 0.0, None
        for ets, eamt, _ in reversed(self.inflows.get(cust, ())):
            if ts - ets > DAY:
                break
            got_n += 1
            got_amt += eamt
            got_last = got_last if got_last is not None else ets

        prior = c.payees.get(payee, 0)
        others = self.device_customers.get(device, set()) - {cust} if device != "UNKNOWN" else ()
        return {
            "log_amount": la,
            "amount_to_balance": 0.0 if no_balance else min(amount / max(float(balance), 1.0), 5.0),
            "amount_zscore": (la - mean) / sd,
            "amount_vs_max": min(amount / c.max_amount, 50.0) if c.max_amount else 1.0,
            "is_round_amount": float(amount >= 100 and amount % 100 == 0),
            "balance_missing": float(no_balance),
            "hour_of_day": float(hour),
            "is_night": float(hour < 5),
            "hour_rarity": 1.0 - (c.hours[hour] + c.hours[hour - 1] + c.hours[(hour + 1) % 24] + 1) / (c.n + 8),
            "is_upi": float(t["channel"] == "UPI"),
            "is_p2p": float(t["txn_type"] == "P2P"),
            "is_collect": float(t["txn_type"] == "COLLECT"),
            "is_ecom": float(t["txn_type"] == "ECOM"),
            "is_atm": float(t["txn_type"] == "ATM"),
            "mins_since_last": min(gap_h, CAP_HOURS) * 60,
            "txn_count_10m": float(n10),
            "txn_count_1h": float(n1),
            "txn_count_24h": float(n24),
            "small_txn_count_1h": float(small),
            "amount_sum_1h": a1,
            "amount_sum_24h": a24,
            "velocity_vs_normal": (n24 + 1) / (pace + 1),
            "distinct_payees_24h": float(len(payees24)),
            "customer_txn_count": float(c.n),
            "is_new_payee": float(prior == 0),
            "payee_prior_count": float(prior),
            "new_payees_24h": float(new24),
            "account_age_days": float(t["account_age_days"]),
            "is_new_device": float(not known_device and device != "UNKNOWN" and c.n > 0),
            "device_age_hours": min((ts - c.devices[device]) / HOUR, CAP_HOURS) if known_device else 0.0,
            "device_customer_count": float(len(others)),
            "is_new_city": float(city != "UNKNOWN" and c.n > 0 and city not in c.cities),
            "is_foreign": float(city in FOREIGN_CITIES),
            "distance_km": km,
            "implied_speed_kmh": min(km / max(gap_h, 1 / 60), 5000.0),
            "failed_logins_24h": float(t["failed_logins_24h"]),
            "hours_since_reset": reset,
            "payee_is_merchant": float(merchant),
            "payee_known_days": min((ts - first_seen) / DAY, 90.0) if first_seen is not None else 0.0,
            "payee_in_count_24h": float(in24),
            "payee_senders_24h": float(len(senders24)),
            "payee_new_sender_ratio_7d": once,
            "payer_in_count_24h": float(got_n),
            "payer_in_amount_24h": got_amt,
            "payer_mins_since_inflow": (ts - got_last) / 60 if got_last is not None else 1440.0,
            "payer_pass_through": min(amount / got_amt, 3.0) if got_amt else 0.0,
        }

    # ------------------------------------------------------------------ writing
    def update(self, t: Mapping[str, Any]) -> None:
        """Record `t` so later transactions can see it."""
        ts, amount = _epoch(t["timestamp"]), float(t["amount"])
        cust, payee, device, city = t["customer_id"], t["beneficiary_id"], t["device_id"], t["city"]
        c = self.customers.setdefault(cust, _Customer())
        new_payee = payee not in c.payees

        c.recent.append((ts, amount, payee, new_payee))
        while c.recent and ts - c.recent[0][0] > DAY:
            c.recent.popleft()
        la = math.log1p(amount)
        c.n += 1
        delta = la - c.mean
        c.mean += delta / c.n
        c.m2 += delta * (la - c.mean)
        c.max_amount = max(c.max_amount, amount)
        c.hours[int(ts % DAY // HOUR)] += 1
        c.payees[payee] = c.payees.get(payee, 0) + 1
        if device != "UNKNOWN":
            c.devices.setdefault(device, ts)
            self.device_customers[device].add(cust)
        if city != "UNKNOWN":
            c.cities.add(city)
            c.last_city = city
        c.first_ts = ts if c.first_ts is None else c.first_ts
        c.last_ts = ts

        self.payee_first_seen.setdefault(payee, ts)
        if t["beneficiary_type"] == "ACCOUNT":
            q = self.inflows.setdefault(payee, deque())
            q.append((ts, amount, cust))
            while q and ts - q[0][0] > WEEK:
                q.popleft()
        self.clock = max(self.clock, ts)

    # -------------------------------------------------------------------- batch
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Features for a time-sorted frame, advancing the state row by row."""
        ts = df["timestamp"].to_numpy(dtype="datetime64[us]").astype("int64") / 1e6
        if len(ts) and (np.any(np.diff(ts) < 0) or ts[0] < self.clock):
            raise ValueError("transactions must be time-ordered and not precede the engine state")
        cols = ["customer_id", "channel", "txn_type", "amount", "beneficiary_id", "beneficiary_type",
                "device_id", "city", "account_balance", "failed_logins_24h",
                "hours_since_credential_reset", "account_age_days"]
        data = [df[c].to_numpy(dtype=object) for c in cols]
        out = np.empty((len(df), len(FEATURE_NAMES)), dtype=np.float32)
        for i, values in enumerate(zip(*data, strict=True)):
            txn = dict(zip(cols, values, strict=True))
            txn["timestamp"] = ts[i]
            out[i] = list(self.compute(txn).values())
            self.update(txn)
        return pd.DataFrame(out, columns=FEATURE_NAMES, index=df.index)


def _epoch(ts: Any) -> float:
    """Seconds since epoch. Naive timestamps are the bank's local time and are used as they are."""
    return float(ts) if isinstance(ts, (int, float)) else pd.Timestamp(ts).timestamp()

"""Synthetic retail-banking simulator (UPI + cards).

Public fraud datasets are either anonymised (ULB: PCA components, no customer key) or have
almost no repeat payers (PaySim), so neither supports device, velocity or mule features. This
simulator supplies a labelled stream with persistent customers, devices and accounts.

Fraud is deliberately *not* cleanly separable:
  * each fraud signal fires only probabilistically;
  * legitimate behaviour includes confounders - new phones, travel, big-ticket purchases,
    shopping bursts, PIN resets, and "collector" accounts that receive from many people and
    sweep funds out just as a mule would;
  * fraud tactics drift in the last 20% of the period (the test window);
  * about 3% of fraud goes unreported and is labelled legitimate.

No real customer data is used anywhere.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .schema import CITIES, FOREIGN_CITIES, HOME_CITIES, LABEL_COLUMNS, RAW_COLUMNS

START = np.datetime64("2026-08-01T00:00:00")
DAY = 86_400

# category -> (median amount in INR, log-sigma, share of merchants)
MERCHANTS = {
    "grocery": (420, 0.7, 0.24), "food": (280, 0.6, 0.22), "fuel": (900, 0.5, 0.08),
    "utilities": (1100, 0.7, 0.08), "fashion": (1500, 0.8, 0.12), "electronics": (4200, 1.0, 0.07),
    "travel": (2600, 1.0, 0.07), "health": (650, 0.8, 0.08), "gaming": (350, 0.9, 0.04),
}
HOUR_WEIGHTS = np.array([1, .5, .3, .2, .3, .8, 2, 4, 6, 8, 9, 9, 10, 9, 8, 7, 8, 10, 12, 13, 12, 9, 5, 2.5])


@dataclass
class SimConfig:
    """Simulation size and seed."""

    n_customers: int = 5000
    n_days: int = 120
    seed: int = 42
    unreported_rate: float = 0.03


class BankSimulator:
    """Generates one reproducible transaction stream."""

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.horizon = cfg.n_days * DAY
        self.drift_start = 0.8 * self.horizon
        self.rows: list[tuple] = []
        self._device_seq = 0
        self._external_seq = 0
        self._build_population()

    # ---------------------------------------------------------------- population
    def _build_population(self) -> None:
        """Create customers, merchants, payee lists, devices and mule accounts."""
        rng, n = self.rng, self.cfg.n_customers
        self.cust = [f"C{i:05d}" for i in range(n)]
        self.home = rng.choice(HOME_CITIES, n)
        self.affluence = rng.lognormal(0, 0.55, n)
        self.rate = np.clip(rng.lognormal(np.log(0.6), 0.6, n), 0.05, 5)
        self.age_days = rng.gamma(2.0, 700, n).astype(int) + 20
        self.balance = 38_000 * self.affluence * rng.lognormal(0, 0.6, n)
        self.upi_share = rng.beta(5, 2.5, n)
        self.hour_shift = rng.normal(0, 1.8, n)

        n_m = max(200, int(n * 0.6))
        cats = list(MERCHANTS)
        self.m_cat = rng.choice(cats, n_m, p=[MERCHANTS[c][2] for c in cats])
        pop = rng.pareto(1.3, n_m) + 0.2
        self.m_pop = pop / pop.sum()

        # Legitimate collectors (landlords, group organisers, home businesses) mimic mules.
        self.collectors = rng.choice(n, max(8, n // 60), replace=False)
        self.payees = [
            np.unique(np.concatenate([
                rng.integers(0, n, rng.integers(2, 8)),
                rng.choice(self.collectors, rng.integers(0, 3)),
            ])) for _ in range(n)
        ]
        self.favs = [rng.choice(n_m, 12, p=self.m_pop) for _ in range(n)]

        # Accounts at other banks. Legitimate customers pay these too; otherwise "external payee"
        # would be a giveaway that only exists in the simulation.
        self.ext_pool = [self._new_external() for _ in range(n)]
        self.ext_payees = [rng.integers(0, n, rng.integers(1, 6)) for _ in range(n)]

        # Devices: a first phone, and for ~30% of customers a genuine replacement mid-period.
        self.dev = [self._new_device() for _ in range(n)]
        self.dev2 = [self._new_device() for _ in range(n)]
        self.dev_switch = np.where(rng.random(n) < 0.3, rng.uniform(0, self.horizon, n), np.inf)

        # Mules: mostly recently opened accounts, each active for a limited window.
        eligible = np.setdiff1d(np.argsort(self.age_days)[: n // 3], self.collectors)
        self.mules = rng.choice(eligible, max(6, n // 65), replace=False)
        self.mule_from = np.sort(rng.uniform(-5 * DAY, self.horizon - 3 * DAY, len(self.mules)))
        self.mule_to = self.mule_from + rng.uniform(8, 25, len(self.mules)) * DAY
        self.mule_in: dict[int, list[tuple[float, float]]] = {int(m): [] for m in self.mules}

    def _new_device(self) -> str:
        self._device_seq += 1
        return f"D{self._device_seq:06d}"

    def _new_external(self) -> str:
        self._external_seq += 1
        return f"X{self._external_seq:05d}"

    def _device_at(self, c: int, t: float) -> str:
        return self.dev2[c] if t >= self.dev_switch[c] else self.dev[c]

    # ------------------------------------------------------------------ helpers
    def _add(self, t, c, channel, ttype, amount, benef, btype, cat, device, city,
             balance=None, logins=0, reset=np.nan, fraud=None):
        """Append one transaction row."""
        if not 0 <= t < self.horizon:
            return
        if balance is None:
            balance = self.balance[c] * self.rng.lognormal(0, 0.45)
        amount = round(float(max(amount, 1)), 2)
        self.rows.append((
            t, self.cust[c], channel, ttype, amount, benef, btype, cat, device, city,
            round(float(max(balance, amount)), 2), int(logins),
            round(float(reset), 1) if reset == reset else np.nan,
            int(self.age_days[c] + t // DAY), int(fraud is not None), fraud or "none",
        ))

    def _merchant_amount(self, c: int, cat: str) -> float:
        med, sig, _ = MERCHANTS[cat]
        return med * self.affluence[c] ** 0.6 * self.rng.lognormal(0, sig)

    @staticmethod
    def _round_amount(x: float) -> float:
        """People type round numbers for P2P transfers."""
        step = 50 if x < 1000 else 100 if x < 5000 else 500
        return max(step, round(x / step) * step)

    # ----------------------------------------------------------------- behaviour
    def _legit(self) -> None:
        """Normal customer behaviour including the confounders listed above."""
        rng = self.rng
        dom_weight = np.array([1.35 if d % 30 < 5 else 1.0 for d in range(self.cfg.n_days)])
        dom_weight *= np.array([1.15 if d % 7 in (0, 1) else 1.0 for d in range(self.cfg.n_days)])
        dom_weight /= dom_weight.sum()
        for c in range(self.cfg.n_customers):
            k = rng.poisson(self.rate[c] * self.cfg.n_days)
            if k == 0:
                continue
            days = rng.choice(self.cfg.n_days, k, p=dom_weight)
            hours = (rng.choice(24, k, p=HOUR_WEIGHTS / HOUR_WEIGHTS.sum()) + self.hour_shift[c]) % 24
            t = days * DAY + (hours + rng.random(k)) * 3600
            # Shopping bursts: some transactions follow another within minutes.
            burst = rng.random(k) < 0.10
            t[burst] = t[rng.integers(0, k, burst.sum())] + rng.exponential(700, burst.sum())
            t.sort()
            trip_day = rng.uniform(0, self.cfg.n_days) if rng.random() < 0.35 else -99
            trip_len = rng.integers(2, 9)
            trip_city = rng.choice(FOREIGN_CITIES if rng.random() < 0.12 else HOME_CITIES)
            reset_at = [rng.uniform(0, self.horizon)] if rng.random() < 0.25 else []
            if np.isfinite(self.dev_switch[c]) and rng.random() < 0.6:
                reset_at.append(self.dev_switch[c] + rng.uniform(0, 3600))
            for ti in t:
                self._legit_txn(c, float(ti), trip_day, trip_len, trip_city, reset_at)

    def _legit_txn(self, c, t, trip_day, trip_len, trip_city, reset_at) -> None:
        rng = self.rng
        travelling = trip_day <= t / DAY < trip_day + trip_len
        city = str(trip_city) if travelling else str(self.home[c])
        logins = rng.poisson(0.07) if rng.random() < 0.97 else rng.integers(1, 5)
        reset = min((t - r) / 3600 for r in reset_at if t >= r) if any(t >= r for r in reset_at) else np.nan
        dev = self._device_at(c, t)
        big = rng.random() < 0.008  # rent deposit, gadget, wedding gift ...
        if rng.random() < self.upi_share[c]:
            if rng.random() < 0.38:  # person to person
                new = rng.random() < 0.10
                amt = 700 * self.affluence[c] ** 0.7 * rng.lognormal(0, 1.0) * (rng.uniform(8, 25) if big else 1)
                kind = "COLLECT" if rng.random() < 0.06 else "P2P"
                if rng.random() < 0.45:  # payee banks elsewhere
                    if new:
                        ext = self._new_external() if rng.random() < 0.6 else str(rng.choice(self.ext_pool))
                    else:
                        ext = self.ext_pool[int(rng.choice(self.ext_payees[c]))]
                    self._add(t, c, "UPI", kind, self._round_amount(amt), ext, "ACCOUNT",
                              "none", dev, city, logins=logins, reset=reset)
                    return
                p = int(rng.integers(0, self.cfg.n_customers)) if new else int(rng.choice(self.payees[c]))
                if p == c:
                    p = (c + 1) % self.cfg.n_customers
                self._add(t, c, "UPI", kind, self._round_amount(amt), self.cust[p], "ACCOUNT",
                          "none", dev, city, logins=logins, reset=reset)
                if p in self.collector_in:
                    self.collector_in[p].append((t, amt))
                return
            channel, ttype = "UPI", "P2M"
        else:
            channel = "CARD"
            ttype = str(rng.choice(["POS", "ECOM", "ATM"], p=[0.5, 0.42, 0.08]))
        if ttype == "ATM":
            amt = max(500, round(2500 * rng.lognormal(0, 0.6) / 500) * 500)
            self._add(t, c, channel, ttype, amt, f"ATM-{city}", "MERCHANT", "cash", dev, city,
                      logins=logins, reset=reset)
            return
        m = int(rng.choice(self.favs[c])) if rng.random() < 0.8 else int(rng.choice(len(self.m_pop), p=self.m_pop))
        cat = str(self.m_cat[m])
        amt = self._merchant_amount(c, cat) * (rng.uniform(6, 20) if big else 1)
        if ttype == "ECOM" and rng.random() < 0.012:
            city = str(rng.choice(FOREIGN_CITIES))  # overseas online merchant
        self._add(t, c, channel, ttype, amt, f"M{m:05d}", "MERCHANT", cat, dev, city,
                  logins=logins, reset=reset)

    def _collector_sweeps(self) -> None:
        """Collectors move pooled money on, sometimes quickly: legitimate, but mule-like."""
        rng = self.rng
        for c, inflow in self.collector_in.items():
            last = -np.inf
            for t, _ in inflow:
                if rng.random() < 0.35 and t - last > 6 * 3600:
                    pooled = sum(a for ti, a in inflow if t - 2 * DAY < ti <= t)
                    to = str(self.ext_pool[c]) if rng.random() < 0.7 else self._new_external()
                    tt = t + rng.exponential(3 * 3600)
                    self._add(tt, c, "UPI", "P2P", self._round_amount(pooled * rng.uniform(0.5, 1.0)),
                              to, "ACCOUNT", "none", self._device_at(c, tt), str(self.home[c]),
                              logins=rng.poisson(0.05))
                    last = t

    # --------------------------------------------------------------------- fraud
    def _victim(self) -> int:
        while True:
            c = int(self.rng.integers(0, self.cfg.n_customers))
            if c not in self.mule_in:
                return c

    def _dest(self, t: float) -> tuple[str, int | None]:
        """Destination of stolen money: an active in-bank mule, or an external account."""
        active = np.where((self.mule_from <= t) & (t < self.mule_to))[0]
        if len(active) and self.rng.random() < 0.7:
            m = int(self.mules[self.rng.choice(active)])
            return self.cust[m], m
        if self.externals and self.rng.random() < 0.4:
            return str(self.rng.choice(self.externals[-6:])), None
        self.externals.append(self._new_external())
        return self.externals[-1], None

    def _fraud_time(self, night: float = 0.3) -> float:
        rng = self.rng
        hour = rng.uniform(0, 6) if rng.random() < night else rng.uniform(8, 23)
        return float(rng.integers(0, self.cfg.n_days) * DAY + hour * 3600)

    def _episodes(self, per_customer_day: float) -> int:
        return int(self.rng.poisson(per_customer_day * self.cfg.n_customers * self.cfg.n_days))

    def _upi_scams(self) -> None:
        """Authorised push-payment scams: the genuine user, on their own phone, is deceived."""
        rng = self.rng
        for _ in range(self._episodes(8.5e-4)):
            c, t = self._victim(), self._fraud_time(0.12)
            drift = 0.6 if t > self.drift_start else 1.0  # smaller tickets to evade limits
            dest, mule = self._dest(t)
            for _ in range(rng.geometric(0.6) if rng.random() < 0.6 else 1):
                amt = self._round_amount(4200 * drift * self.affluence[c] ** 0.5 * rng.lognormal(0, 0.9))
                self._add(t, c, "UPI", "COLLECT" if rng.random() < 0.38 else "P2P", amt, dest, "ACCOUNT",
                          "none", self._device_at(c, t), str(self.home[c]), logins=rng.poisson(0.12),
                          fraud="upi_scam")
                if mule is not None:
                    self.mule_in[mule].append((t, amt))
                t += rng.exponential(1500)

    def _card_fraud(self) -> None:
        """Card-not-present fraud, often after a small probing transaction."""
        rng = self.rng
        for _ in range(self._episodes(3.0e-4)):
            c, t = self._victim(), self._fraud_time(0.4)
            device = self._new_device() if rng.random() < 0.8 else self._device_at(c, t)
            city = str(rng.choice(FOREIGN_CITIES if rng.random() < 0.35 else HOME_CITIES))
            if rng.random() < 0.3:
                city = str(self.home[c])
            probe = rng.random() < 0.45
            for i in range(rng.integers(1, 7)):
                m = int(rng.choice(len(self.m_pop), p=self.m_pop))
                amt = rng.uniform(5, 90) if probe and i == 0 else 3800 * rng.lognormal(0, 0.9)
                self._add(t, c, "CARD", "ECOM", amt, f"M{m:05d}", "MERCHANT", str(self.m_cat[m]),
                          device, city, logins=rng.poisson(0.1), fraud="card_fraud")
                t += rng.exponential(1300)

    def _card_testing(self) -> None:
        """Velocity attack: many tiny authorisations in minutes to find live cards."""
        rng = self.rng
        for _ in range(self._episodes(6.0e-5)):
            c, t = self._victim(), self._fraud_time(0.5)
            device = self._new_device()
            for _ in range(rng.integers(5, 15)):
                m = int(rng.choice(len(self.m_pop), p=self.m_pop))
                self._add(t, c, "CARD", "ECOM", rng.uniform(2, 180), f"M{m:05d}", "MERCHANT",
                          str(self.m_cat[m]), device, str(self.home[c]) if rng.random() < 0.6
                          else str(rng.choice(HOME_CITIES)), fraud="card_testing")
                t += rng.exponential(90)

    def _account_takeover(self) -> None:
        """Credential theft, usually a new device, then transfers that drain the balance."""
        rng = self.rng
        for _ in range(self._episodes(2.4e-4)):
            c, t = self._victim(), self._fraud_time(0.45)
            drifted = t > self.drift_start
            device = self._new_device() if rng.random() < (0.65 if drifted else 0.85) else self._device_at(c, t)
            logins = rng.integers(1, 7) if rng.random() < (0.45 if drifted else 0.6) else 0
            reset0 = rng.uniform(0.1, 6) if rng.random() < 0.6 else np.nan
            bal = self.balance[c] * rng.lognormal(0, 0.45)
            city = str(self.home[c]) if rng.random() < 0.5 else str(rng.choice(HOME_CITIES))
            t0 = t
            for _ in range(rng.integers(1, 6)):
                amt = self._round_amount(bal * rng.uniform(0.12, 0.6))
                dest, mule = self._dest(t)
                self._add(t, c, "UPI", "P2P", amt, dest, "ACCOUNT", "none", device, city, balance=bal,
                          logins=logins, reset=reset0 + (t - t0) / 3600, fraud="account_takeover")
                if mule is not None:
                    self.mule_in[mule].append((t, amt))
                bal = max(bal - amt, 200)
                t += rng.exponential(1100)

    def _mule_forwarding(self) -> None:
        """Mules pass received funds on, keeping a small cut."""
        rng = self.rng
        for m, inflow in self.mule_in.items():
            handler = [self._new_external() for _ in range(2)]
            for t, amt in inflow:
                if rng.random() < 0.15:
                    continue  # some funds stay put or leave via another bank
                delay = rng.exponential(5400 if t > self.drift_start else 2700) + 60
                if rng.random() < 0.25:
                    self._add(t + delay, m, "CARD", "ATM", max(500, round(amt * 0.9 / 500) * 500),
                              f"ATM-{self.home[m]}", "MERCHANT", "cash", self._device_at(m, t),
                              str(self.home[m]), balance=amt * rng.uniform(1, 1.6), fraud="mule_activity")
                    continue
                parts = rng.integers(1, 3)
                for _ in range(parts):
                    self._add(t + delay, m, "UPI", "P2P",
                              self._round_amount(amt * rng.uniform(0.82, 0.97) / parts),
                              str(rng.choice(handler)), "ACCOUNT", "none", self._device_at(m, t),
                              str(self.home[m]), balance=amt * rng.uniform(1, 1.6),
                              logins=rng.poisson(0.1), fraud="mule_activity")
                    delay += rng.exponential(300)

    # --------------------------------------------------------------------- build
    def run(self) -> pd.DataFrame:
        """Generate the full, time-ordered stream with labels."""
        self.collector_in: dict[int, list] = {int(c): [] for c in self.collectors}
        self.externals: list[str] = []
        self._legit()
        self._collector_sweeps()
        self._upi_scams()
        self._card_fraud()
        self._card_testing()
        self._account_takeover()
        self._mule_forwarding()

        cols = ["t", *RAW_COLUMNS[2:], *LABEL_COLUMNS]
        df = pd.DataFrame(self.rows, columns=cols).sort_values("t", kind="stable").reset_index(drop=True)
        df.insert(0, "txn_id", [f"T{i:07d}" for i in range(len(df))])
        df["timestamp"] = START + (df.pop("t") * 1000).astype("int64").astype("timedelta64[ms]")

        # Unreported fraud: the bank never learns about it, so the label is 0.
        hidden = (df["is_fraud"] == 1) & (self.rng.random(len(df)) < self.cfg.unreported_rate)
        df.loc[hidden, ["is_fraud", "fraud_type"]] = [0, "none"]
        return df[RAW_COLUMNS + LABEL_COLUMNS]


def corrupt(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Inject realistic feed defects so the cleaning stage has real work to do."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S.%f")
    n = len(out)
    out.loc[rng.random(n) < 0.010, "account_balance"] = np.nan
    out.loc[rng.random(n) < 0.004, "city"] = None
    out.loc[rng.random(n) < 0.003, "device_id"] = None
    bad = rng.choice(n, max(4, n // 5000), replace=False)
    half = len(bad) // 2
    out.loc[bad[:half], "amount"] = -out.loc[bad[:half], "amount"]
    out.loc[bad[half:], "timestamp"] = "not-a-date"
    dups = out.iloc[rng.choice(n, max(2, n // 2000), replace=False)]
    return pd.concat([out, dups], ignore_index=True)


def simulate(cfg: SimConfig, dirty: bool = True) -> pd.DataFrame:
    """Simulate a stream; `dirty=True` mimics the raw feed a bank would actually receive."""
    df = BankSimulator(cfg).run()
    return corrupt(df, cfg.seed) if dirty else df


__all__ = ["CITIES", "BankSimulator", "SimConfig", "corrupt", "simulate"]

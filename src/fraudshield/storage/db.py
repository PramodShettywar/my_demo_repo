"""SQLite operational store. All SQL lives here and every value is bound as a parameter.

Simulation ground truth is never written to this database, so neither the API nor the agent can
reveal it.
"""

import json
import sqlite3
from collections.abc import Iterable
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS transactions (
  txn_id TEXT PRIMARY KEY, timestamp TEXT NOT NULL, customer_id TEXT NOT NULL, channel TEXT NOT NULL,
  txn_type TEXT NOT NULL, amount REAL NOT NULL, beneficiary_id TEXT NOT NULL, beneficiary_type TEXT NOT NULL,
  merchant_category TEXT, device_id TEXT, city TEXT, account_balance REAL, failed_logins_24h INTEGER,
  hours_since_credential_reset REAL, account_age_days INTEGER,
  source TEXT NOT NULL DEFAULT 'batch',
  probability REAL, risk TEXT, pattern TEXT, model_version TEXT, features BLOB
);
CREATE TABLE IF NOT EXISTS reviews (
  id INTEGER PRIMARY KEY AUTOINCREMENT, txn_id TEXT NOT NULL REFERENCES transactions(txn_id),
  status TEXT NOT NULL, note TEXT NOT NULL DEFAULT '', analyst TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""
INDEXES = """
CREATE INDEX IF NOT EXISTS ix_customer ON transactions(customer_id, timestamp);
CREATE INDEX IF NOT EXISTS ix_beneficiary ON transactions(beneficiary_id, timestamp);
CREATE INDEX IF NOT EXISTS ix_device ON transactions(device_id, timestamp);
CREATE INDEX IF NOT EXISTS ix_scored ON transactions(timestamp) WHERE probability IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_alerts ON transactions(probability) WHERE risk != 'LOW';
CREATE INDEX IF NOT EXISTS ix_reviews ON reviews(txn_id, id);
"""
TXN = ("txn_id", "timestamp", "customer_id", "channel", "txn_type", "amount", "beneficiary_id",
       "beneficiary_type", "merchant_category", "device_id", "city", "account_balance",
       "failed_logins_24h", "hours_since_credential_reset", "account_age_days")
REVIEW_STATUSES = ("UNREVIEWED", "IN_REVIEW", "CONFIRMED_FRAUD", "FALSE_POSITIVE")

_PUBLIC = ", ".join(f"t.{c}" for c in (*TXN, "source", "probability", "risk", "pattern", "model_version"))
_STATUS = "COALESCE((SELECT status FROM reviews r WHERE r.txn_id = t.txn_id ORDER BY r.id DESC LIMIT 1), 'UNREVIEWED')"
_SORTS = {"timestamp": "t.timestamp", "probability": "t.probability", "amount": "t.amount"}


class Store:
    """Thin repository. One short-lived connection per operation keeps it thread-safe."""

    def __init__(self, path: Path):
        self.path = Path(path)

    @contextmanager
    def connect(self):
        """Connection that commits on success, rolls back on error and always closes."""
        con = sqlite3.connect(self.path, timeout=15)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        try:
            with con:
                yield con
        finally:
            con.close()

    def _all(self, sql: str, args: Iterable = ()) -> list[dict]:
        with self.connect() as con:
            return [dict(r) for r in con.execute(sql, tuple(args))]

    def _one(self, sql: str, args: Iterable = ()) -> dict | None:
        rows = self._all(sql, args)
        return rows[0] if rows else None

    # ------------------------------------------------------------------- write
    def create(self, df: pd.DataFrame, meta: dict) -> None:
        """Build a fresh database from scored transactions, replacing the file atomically."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        final, tmp = self.path, self.path.with_suffix(".building")
        tmp.unlink(missing_ok=True)
        cols = (*TXN, "source", "probability", "risk", "pattern", "model_version", "features")
        rows = df[list(cols)].astype(object)
        rows = rows.where(rows.notna(), None)
        con = sqlite3.connect(tmp)
        try:
            con.executescript(SCHEMA)
            con.executemany(f"INSERT INTO transactions ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                            rows.itertuples(index=False, name=None))
            con.executemany("INSERT INTO meta VALUES (?, ?)", [(k, json.dumps(v)) for k, v in meta.items()])
            con.executescript(INDEXES)
            con.commit()
        finally:
            con.close()
        tmp.replace(final)

    def insert_scored(self, txn: dict, features: np.ndarray) -> None:
        """Persist one transaction scored through the API."""
        cols = (*TXN, "source", "probability", "risk", "pattern", "model_version")
        with self.connect() as con:
            con.execute(f"INSERT INTO transactions ({','.join(cols)}, features) VALUES ({','.join('?' * (len(cols) + 1))})",
                        (*(txn.get(c) for c in cols), pack(features)))

    def add_review(self, txn_id: str, status: str, note: str, analyst: str) -> dict:
        """Append an analyst decision. History is kept; the latest entry is current."""
        now = datetime.now(UTC).isoformat(timespec="seconds")
        with self.connect() as con:
            con.execute("INSERT INTO reviews (txn_id, status, note, analyst, created_at) VALUES (?,?,?,?,?)",
                        (txn_id, status, note, analyst, now))
        return {"txn_id": txn_id, "status": status, "note": note, "analyst": analyst, "created_at": now}

    # -------------------------------------------------------------------- read
    def meta(self, key: str):
        """Build-time metadata value."""
        row = self._one("SELECT value FROM meta WHERE key = ?", (key,))
        return json.loads(row["value"]) if row else None

    def get(self, txn_id: str) -> dict | None:
        """One transaction with its current review status."""
        return self._one(f"SELECT {_PUBLIC}, {_STATUS} AS review_status FROM transactions t WHERE t.txn_id = ?", (txn_id,))

    def features(self, txn_id: str) -> np.ndarray | None:
        """Exact feature vector the model scored."""
        row = self._one("SELECT features FROM transactions WHERE txn_id = ?", (txn_id,))
        return unpack(row["features"]) if row and row["features"] else None

    def reviews(self, txn_id: str) -> list[dict]:
        """Analyst decisions, newest first."""
        return self._all("SELECT status, note, analyst, created_at FROM reviews WHERE txn_id = ? ORDER BY id DESC", (txn_id,))

    def search(self, *, risk=(), channel=None, pattern=None, status=None, q=None, min_amount=None, max_amount=None,
               start=None, end=None, alerts_only=False, sort="timestamp", descending=True,
               limit=50, offset=0) -> tuple[list[dict], int]:
        """Filter scored transactions. Returns (page, total matches)."""
        where, args = ["t.probability IS NOT NULL"], []
        if alerts_only:
            where.append("t.risk != 'LOW'")
        if risk:
            where.append(f"t.risk IN ({','.join('?' * len(risk))})")
            args += list(risk)
        for col, op, val in (("t.channel", "=", channel), ("t.pattern", "=", pattern), ("t.amount", ">=", min_amount),
                             ("t.amount", "<=", max_amount), ("t.timestamp", ">=", start), ("t.timestamp", "<=", end),
                             (_STATUS, "=", status)):
            if val is not None:
                where.append(f"{col} {op} ?")
                args.append(val)
        if q:
            where.append("? IN (t.txn_id, t.customer_id, t.beneficiary_id, t.device_id)")
            args.append(q.strip().upper())
        cond = " AND ".join(where)
        total = self._one(f"SELECT COUNT(*) AS n FROM transactions t WHERE {cond}", args)["n"]
        order = f"{_SORTS[sort]} {'DESC' if descending else 'ASC'}, t.txn_id"
        rows = self._all(f"SELECT {_PUBLIC}, {_STATUS} AS review_status FROM transactions t WHERE {cond} "
                         f"ORDER BY {order} LIMIT ? OFFSET ?", (*args, limit, offset))
        return rows, total

    def related(self, txn: dict, hours: int = 72, limit: int = 40) -> list[dict]:
        """Transactions sharing the customer, payee account or device within +/- `hours`.

        Also follows the money one hop: credits into the payer and debits from the payee.
        """
        ts = pd.Timestamp(txn["timestamp"])
        lo, hi = (iso(ts + pd.Timedelta(hours=h)) for h in (-hours, hours))
        links = [("same customer", "customer_id", txn["customer_id"]),
                 ("credit into payer", "beneficiary_id", txn["customer_id"])]
        if txn["beneficiary_type"] == "ACCOUNT":
            links += [("same payee", "beneficiary_id", txn["beneficiary_id"]),
                      ("onward from payee", "customer_id", txn["beneficiary_id"])]
        if txn["device_id"] not in (None, "UNKNOWN"):
            links.append(("same device", "device_id", txn["device_id"]))
        found: dict[str, dict] = {}
        for link, col, value in links:
            for r in self._all(f"SELECT {_PUBLIC}, {_STATUS} AS review_status FROM transactions t WHERE t.{col} = ? "
                               "AND t.timestamp BETWEEN ? AND ? AND t.txn_id != ? ORDER BY t.timestamp DESC LIMIT ?",
                               (value, lo, hi, txn["txn_id"], limit)):
                found.setdefault(r["txn_id"], {**r, "links": []})["links"].append(link)
        return sorted(found.values(), key=lambda r: (-(r["probability"] or 0), r["timestamp"]))[:limit]

    def account_summary(self, account_id: str) -> dict | None:
        """Activity of one account as payer and as payee."""
        paid = self._one("""SELECT COUNT(*) n, COALESCE(SUM(amount),0) total, AVG(amount) mean, MAX(amount) max,
            COUNT(DISTINCT beneficiary_id) payees, COUNT(DISTINCT device_id) devices, MIN(timestamp) first,
            MAX(timestamp) last, SUM(probability IS NOT NULL) scored, SUM(COALESCE(risk, 'LOW') != 'LOW') alerts
            FROM transactions WHERE customer_id = ?""", (account_id,))
        got = self._one("""SELECT COUNT(*) n, COALESCE(SUM(amount),0) total, COUNT(DISTINCT customer_id) senders,
            MIN(timestamp) first, MAX(timestamp) last, SUM(COALESCE(risk, 'LOW') != 'LOW') alerts
            FROM transactions WHERE beneficiary_id = ?""", (account_id,))
        if not paid["n"] and not got["n"]:
            return None
        return {"account_id": account_id, "as_payer": paid, "as_payee": got}

    def overview(self) -> dict:
        """Headline counts for the scored window."""
        o = self._one("""SELECT COUNT(*) total, SUM(risk != 'LOW') alerts, SUM(amount) volume,
            SUM(CASE WHEN risk != 'LOW' THEN amount ELSE 0 END) alert_value,
            COUNT(DISTINCT customer_id) customers, MIN(timestamp) start, MAX(timestamp) end
            FROM transactions WHERE probability IS NOT NULL""")
        o["by_risk"] = {r["risk"]: r["n"] for r in self._all(
            "SELECT risk, COUNT(*) n FROM transactions WHERE probability IS NOT NULL GROUP BY risk")}
        o["by_review"] = {r["s"]: r["n"] for r in self._all(
            f"SELECT {_STATUS} s, COUNT(*) n FROM transactions t WHERE t.risk != 'LOW' GROUP BY s")}
        return o

    def trends(self) -> dict:
        """Daily, hourly, channel and pattern aggregates over the scored window."""
        base = "FROM transactions WHERE probability IS NOT NULL"
        return {
            "daily": self._all(f"""SELECT substr(timestamp,1,10) day, COUNT(*) total, SUM(risk!='LOW') alerts,
                SUM(risk='CRITICAL') critical, SUM(risk='HIGH') high, SUM(risk='MEDIUM') medium,
                SUM(CASE WHEN risk!='LOW' THEN amount ELSE 0 END) alert_value {base} GROUP BY day ORDER BY day"""),
            "hourly": self._all(f"""SELECT CAST(substr(timestamp,12,2) AS INT) hour, COUNT(*) total,
                SUM(risk!='LOW') alerts {base} GROUP BY hour ORDER BY hour"""),
            "by_type": self._all(f"""SELECT channel, txn_type, COUNT(*) total, SUM(risk!='LOW') alerts {base}
                GROUP BY channel, txn_type ORDER BY total DESC"""),
            "by_pattern": self._all(f"""SELECT pattern, COUNT(*) alerts, SUM(amount) value {base}
                AND risk != 'LOW' GROUP BY pattern ORDER BY alerts DESC"""),
            "histogram": self._all(f"""SELECT MIN(CAST(probability*20 AS INT),19) bin, COUNT(*) n {base}
                GROUP BY bin ORDER BY bin"""),
        }

    def top_accounts(self, role: str = "payee", limit: int = 10) -> list[dict]:
        """Accounts with the most alerts, as payer or as payee."""
        col = {"payee": "beneficiary_id", "payer": "customer_id"}[role]
        extra = "AND beneficiary_type = 'ACCOUNT'" if role == "payee" else ""
        other = "customer_id" if role == "payee" else "beneficiary_id"
        return self._all(f"""SELECT {col} account_id, COUNT(*) alerts, SUM(amount) alert_value,
            COUNT(DISTINCT {other}) counterparties, MAX(probability) max_probability FROM transactions
            WHERE risk != 'LOW' {extra} GROUP BY {col} ORDER BY alerts DESC, alert_value DESC LIMIT ?""", (limit,))

    def api_transactions(self) -> list[dict]:
        """Transactions committed through the API, replayed into the feature engine at start-up."""
        return self._all(f"SELECT {', '.join(TXN)} FROM transactions WHERE source = 'api' ORDER BY timestamp, rowid")


def iso(ts) -> str:
    """Fixed-width timestamp, so text comparison equals time comparison."""
    return pd.Timestamp(ts).strftime("%Y-%m-%dT%H:%M:%S")


def pack(x: np.ndarray) -> bytes:
    """Feature vector to bytes."""
    return np.asarray(x, dtype="<f4").tobytes()


def unpack(b: bytes) -> np.ndarray:
    """Bytes to feature vector."""
    return np.frombuffer(b, dtype="<f4")

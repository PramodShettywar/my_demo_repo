"""Canonical transaction schema shared by the simulator, the validator and the API."""

# Every raw transaction carries these columns.
RAW_COLUMNS = [
    "txn_id", "timestamp", "customer_id", "channel", "txn_type", "amount",
    "beneficiary_id", "beneficiary_type", "merchant_category", "device_id", "city",
    "account_balance", "failed_logins_24h", "hours_since_credential_reset", "account_age_days",
]
# Ground truth. Never a model input, never exposed through the API or the agent.
LABEL_COLUMNS = ["is_fraud", "fraud_type"]

CHANNELS = ("UPI", "CARD")
TXN_TYPES = {
    "UPI": ("P2P", "P2M", "COLLECT"),
    "CARD": ("POS", "ECOM", "ATM"),
}
BENEFICIARY_TYPES = ("ACCOUNT", "MERCHANT")

# City -> (latitude, longitude). Used for the implied-travel-speed feature.
CITIES = {
    "Mumbai": (19.08, 72.88), "Delhi": (28.61, 77.21), "Bengaluru": (12.97, 77.59),
    "Hyderabad": (17.39, 78.49), "Chennai": (13.08, 80.27), "Kolkata": (22.57, 88.36),
    "Pune": (18.52, 73.86), "Ahmedabad": (23.02, 72.57), "Jaipur": (26.91, 75.79),
    "Lucknow": (26.85, 80.95), "Surat": (21.17, 72.83), "Indore": (22.72, 75.86),
    "Kochi": (9.93, 76.27), "Mangaluru": (12.91, 74.86), "Bhopal": (23.26, 77.41),
    "Patna": (25.59, 85.14), "Nagpur": (21.15, 79.09), "Chandigarh": (30.73, 76.78),
    "Dubai": (25.20, 55.27), "Singapore": (1.35, 103.82), "London": (51.51, -0.13),
}
FOREIGN_CITIES = ("Dubai", "Singapore", "London")
HOME_CITIES = tuple(c for c in CITIES if c not in FOREIGN_CITIES)

FRAUD_TYPES = ("upi_scam", "card_fraud", "card_testing", "account_takeover", "mule_activity")

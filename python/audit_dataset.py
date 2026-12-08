"""
Project 13 - Consolidated Dataset Audit and Freeze

Audits the original synthetic transaction dataset.
No automatic data modification is performed.
"""

import csv
import hashlib
import json
import math
import re

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "transactions.csv"
OUTPUT = ROOT / "output"

OUTPUT.mkdir(exist_ok=True)

FIELDS = [
    "transaction_id",
    "transaction_timestamp",
    "customer_id",
    "transaction_amount",
    "transaction_type",
    "merchant_category",
    "payment_channel",
    "device_type",
    "customer_account_age_days",
    "avg_transaction_amount_30d",
    "transactions_last_24h",
    "failed_attempts_last_24h",
    "new_device_flag",
    "international_transaction_flag",
    "location_mismatch_flag",
    "is_fraud"
]

BINARY = FIELDS[-4:]

COUNTS = FIELDS[8:9] + FIELDS[10:12]

CATEGORIES = {
    "transaction_type": {
        "purchase", "transfer", "bill_payment"
    },
    "merchant_category": {
        "retail", "grocery", "travel",
        "electronics", "services", "other"
    },
    "payment_channel": {
        "mobile", "web", "pos"
    },
    "device_type": {
        "phone", "computer", "terminal"
    }
}

DEVICE = {
    "mobile": "phone",
    "web": "computer",
    "pos": "terminal"
}

START = datetime(2026, 1, 1)
END = datetime(2026, 10, 28)


# ============================================================
# 2. VALIDATION FUNCTIONS
# ============================================================

def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def valid_amount(value):

    try:

        number = float(value)

        return (
            math.isfinite(number)
            and number > 0
        )

    except (TypeError, ValueError):

        return False


def valid_int(value, upper=None):

    if not isinstance(value, str):
        return False

    if not re.fullmatch(r"\d+", value):
        return False

    return upper is None or int(value) <= upper


def parse_time(value):

    try:

        return datetime.strptime(
            value,
            "%Y-%m-%d %H:%M:%S"
        )

    except (TypeError, ValueError):

        return None


# ============================================================
# 3. CONSOLIDATED DATA QUALITY AUDIT
# ============================================================

def main():

    with DATA.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        header = reader.fieldnames
        rows = list(reader)

    n = len(rows)

    checks = {}

    def check(name, condition):

        checks[name] = (
            "PASS" if condition else "FAIL"
        )

        print(f"{name:<50} | {checks[name]}")

    print("=" * 75)
    print("PROJECT 13 - DATASET AUDIT")
    print("=" * 75)

    missing = {
        column: sum(
            not (row.get(column) or "").strip()
            for row in rows
        )
        for column in FIELDS
    }

    check(
        "Exact schema and column order",
        header == FIELDS
    )

    check(
        "Expected 15,000 rows",
        n == 15000
    )

    check(
        "No malformed CSV rows",
        all(set(row) == set(FIELDS) for row in rows)
    )

    check(
        "No missing values",
        sum(missing.values()) == 0
    )

    ids = [
        row.get("transaction_id") or ""
        for row in rows
    ]

    check(
        "Unique transaction IDs",
        len(set(ids)) == n
    )

    check(
        "Valid transaction ID format",
        all(
            re.fullmatch(r"T\d{6}", value)
            for value in ids
        )
    )

    check(
        "Valid customer ID format",
        all(
            re.fullmatch(
                r"C\d{5}",
                row.get("customer_id") or ""
            )
            for row in rows
        )
    )

    timestamps = [
        parse_time(
            row.get("transaction_timestamp")
        )
        for row in rows
    ]

    dates_ok = all(
        timestamp is not None
        for timestamp in timestamps
    )

    check(
        "Valid timestamps",
        dates_ok
    )

    check(
        "Expected historical period",
        dates_ok and all(
            START <= timestamp < END
            for timestamp in timestamps
        )
    )

    check(
        "Strict chronological ordering",
        dates_ok and all(
            first < second
            for first, second in zip(
                timestamps,
                timestamps[1:]
            )
        )
    )

    for column in [
        "transaction_amount",
        "avg_transaction_amount_30d"
    ]:

        check(
            f"Positive finite {column}",
            all(
                valid_amount(row.get(column))
                for row in rows
            )
        )

    for column, allowed in CATEGORIES.items():

        check(
            f"Valid {column}",
            all(
                row.get(column) in allowed
                for row in rows
            )
        )

    check(
        "Device-channel consistency",
        all(
            DEVICE.get(
                row.get("payment_channel")
            ) == row.get("device_type")
            for row in rows
        )
    )

    for column, upper in zip(
        COUNTS,
        (None, 30, 8)
    ):

        check(
            f"Valid {column}",
            all(
                valid_int(row.get(column), upper)
                for row in rows
            )
        )

    for column in BINARY:

        check(
            f"Binary {column}",
            all(
                row.get(column) in {"0", "1"}
                for row in rows
            )
        )


    # ========================================================
    # 4. CUSTOMER CONSISTENCY AND TARGET VALIDATION
    # ========================================================

    ages = defaultdict(set)

    age_ok = dates_ok and all(
        valid_int(row.get(COUNTS[0]))
        for row in rows
    )

    if age_ok:

        for row, timestamp in zip(
            rows,
            timestamps
        ):

            baseline_age = (
                int(row[COUNTS[0]])
                - (timestamp - START).days
            )

            ages[row.get("customer_id")].add(
                baseline_age
            )

    check(
        "Customer account-age consistency",
        age_ok and all(
            len(values) == 1
            and 30 <= next(iter(values)) <= 2500
            for values in ages.values()
        )
    )

    labels = Counter(
        row.get("is_fraud")
        for row in rows
    )

    rate = labels["1"] / n if n else 0

    check(
        "Both target classes present",
        labels["0"] > 0 and labels["1"] > 0
    )

    check(
        "Fraud prevalence within designed 3-5%",
        0.03 <= rate <= 0.05
    )

    if "FAIL" in checks.values():

        failure_report = {
            "checks": checks,
            "missing_by_column": missing,
            "overall_status": "FAIL"
        }

        (
            OUTPUT / "dataset_audit_report.json"
        ).write_text(
            json.dumps(failure_report, indent=2),
            encoding="utf-8"
        )

        raise SystemExit(
            "DATASET QA: FAIL. "
            "No data changed; freeze not performed."
        )


    # ========================================================
    # 5. PROPOSED CHRONOLOGICAL PARTITIONS
    # ========================================================

    split_points = (
        0,
        int(n * 0.70),
        int(n * 0.85),
        n
    )

    partitions = []

    for name, a, b in zip(
        ("train", "validation", "test"),
        split_points,
        split_points[1:]
    ):

        fraud = sum(
            int(row["is_fraud"])
            for row in rows[a:b]
        )

        partitions.append({
            "partition": name,

            "start": timestamps[a].isoformat(
                sep=" "
            ),

            "end": timestamps[b - 1].isoformat(
                sep=" "
            ),

            "rows": b - a,

            "fraud_cases": fraud,

            "fraud_rate_pct": round(
                100 * fraud / (b - a),
                4
            )
        })

    check(
        "Both classes and >=30 positives per split",
        all(
            30 <= part["fraud_cases"] < part["rows"]
            for part in partitions
        )
    )

    check(
        "Non-overlapping chronological partitions",
        all(
            first["end"] < second["start"]
            for first, second in zip(
                partitions,
                partitions[1:]
            )
        )
    )

    print("\n===== TARGET AND SPLIT SUMMARY =====")

    print("Rows:", n, "| Columns:", len(header))
    print("Unique customers:", len(ages))
    print("Legitimate:", labels["0"])
    print("Fraud:", labels["1"])
    print(f"Fraud prevalence: {100 * rate:.4f}%")

    for part in partitions:

        print(
            f"{part['partition']:<12} | "
            f"{part['rows']:>5} rows | "
            f"{part['fraud_cases']:>3} fraud | "
            f"{part['fraud_rate_pct']:.4f}% | "
            f"{part['start']} to {part['end']}"
        )


    # ========================================================
    # 6. DATASET AUDIT REPORT
    # ========================================================

    status = (
        "FAIL"
        if "FAIL" in checks.values()
        else "PASS"
    )

    digest = file_hash(DATA)

    report = {

        "dataset": "data/transactions.csv",

        "synthetic": True,

        "seed": 42,

        "row_count": n,

        "column_count": len(header),

        "columns": header,

        "unique_customers": len(ages),

        "date_start": timestamps[0].isoformat(
            sep=" "
        ),

        "date_end": timestamps[-1].isoformat(
            sep=" "
        ),

        "missing_by_column": missing,

        "cleaning_actions": [],

        "target_distribution": {
            "legitimate": labels["0"],
            "fraud": labels["1"],
            "fraud_rate_pct": round(
                100 * rate,
                4
            )
        },

        "proposed_partitions": partitions,

        "checks": checks,

        "historical_feature_assumption": (
            "Simulated pre-transaction snapshots, "
            "not reconstructed event histories."
        ),

        "label_availability_assumption": (
            "Synthetic reference labels assumed "
            "available for historical evaluation."
        ),

        "excluded_predictors": [
            "transaction_id",
            "customer_id",
            "is_fraud"
        ],

        "sha256": digest,

        "generator_sha256": file_hash(
            ROOT / "python" / "generate_data.py"
        ),

        "overall_status": status

    }

    (
        OUTPUT / "dataset_audit_report.json"
    ).write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )


    # ========================================================
    # 7. DATASET FREEZE
    # ========================================================

    if status != "PASS":

        raise SystemExit(
            "DATASET QA: FAIL. Freeze not performed."
        )

    manifest = (
        OUTPUT / "dataset_freeze_manifest.json"
    )

    if manifest.exists():

        previous = json.loads(
            manifest.read_text(
                encoding="utf-8"
            )
        )

        if previous["sha256"] != digest:

            raise SystemExit(
                "Existing frozen dataset hash differs. "
                "Freeze not overwritten."
            )

    else:

        report["frozen_at_utc"] = datetime.now(
            timezone.utc
        ).isoformat()

        manifest.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8"
        )


    # ========================================================
    # 8. FINAL QA SUMMARY
    # ========================================================

    print("\n===== FINAL DATASET QA =====")

    passed = sum(
        value == "PASS"
        for value in checks.values()
    )

    print(
        f"Checks passed: {passed}/{len(checks)}"
    )

    print(
        "Missing values:",
        sum(missing.values())
    )

    print("Cleaning actions: 0")
    print("SHA-256:", digest)
    print("DATASET FREEZE: PASS")
    print("Manifest:", manifest)


# ============================================================
# 9. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
"""Generate the single synthetic transaction dataset after preflight.
Historical inputs are simulated pre-transaction snapshots, not computed from future rows.
Labels are stochastic simulated outcomes; not real fraud investigations.
"""
from pathlib import Path
import csv
import math
import random
from datetime import datetime, timedelta

ROOT = Path(__file__).resolve().parents[1]
N = 15000
SEED = 42
FIELDS = "transaction_id transaction_timestamp customer_id transaction_amount transaction_type merchant_category payment_channel device_type customer_account_age_days avg_transaction_amount_30d transactions_last_24h failed_attempts_last_24h new_device_flag international_transaction_flag location_mismatch_flag is_fraud".split()

def main():
    rng = random.Random(SEED)
    customers = [(rng.lognormvariate(7.6, 0.8), rng.randint(30, 2500), rng.gauss(0, .35)) for _ in range(2200)]
    start = datetime(2026, 1, 1)
    times = sorted(rng.sample(range(300 * 86400), N))
    path = ROOT / "data" / "transactions.csv"
    path.parent.mkdir(exist_ok=True)
    # Avoid silently overwriting the business dataset.
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for i, sec in enumerate(times, 1):
            cid = rng.randrange(len(customers))
            base, age, propensity = customers[cid]
            timestamp = start + timedelta(seconds=sec)
            avg = max(10, base * rng.lognormvariate(0, .2))
            amount = max(1, avg * rng.lognormvariate(-.12, .95))
            count = min(30, int(rng.expovariate(.32)))
            fails = min(8, int(rng.expovariate(1.65)))
            new = int(rng.random() < .12)
            intl = int(rng.random() < .09)
            mismatch = int(rng.random() < (.16 if intl else .045))
            kind = rng.choices(["purchase", "transfer", "bill_payment"], [65,25,10])[0]
            channel = rng.choices(["mobile", "web", "pos"], [55,25,20])[0]
            device = {"mobile":"phone", "web":"computer", "pos":"terminal"}[channel]
            category = rng.choice(["retail", "grocery", "travel", "electronics", "services", "other"])
            logit = -4.6 + .65*math.log1p(amount/avg) + .09*count + .36*fails + .85*new + .5*intl + .9*mismatch + .22*(kind=="transfer") + .4*(timestamp.hour<5) + propensity + rng.gauss(0,.6)
            fraud = int(rng.random() < 1/(1+math.exp(-logit)))
            writer.writerow([f"T{i:06d}", timestamp.isoformat(sep=" "), f"C{cid+1:05d}", round(amount,2),kind,category,channel,device,age+sec//86400,round(avg,2),count,fails,new,intl,mismatch,fraud])
    print(f"Created {path}: {N} rows; seed={SEED}. Measure actual prevalence during QA.")

if __name__ == "__main__":
    main()

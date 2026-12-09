"""Rule-based generator for synthetic risk-scenario transaction CSVs (same format as data/sample/transaction.csv).

Each scenario defines a household profile: paychecks (fixed days, small jitter), fixed monthly bills, optional
irregular income, and variable spending merchants (daily probability x amount range). Variable spending is scaled
by bisection so the 9-month history (2026-03-01 to 2026-11-30) ends at the scenario's target balance. Seeds are
fixed, so output is reproducible. All merchants, employers and amounts are fictional.

    python scripts/generate_risk_scenarios.py data/sample            # all scenarios
    python scripts/generate_risk_scenarios.py data/sample student    # one scenario
"""
import calendar
import random
import sys
from datetime import date, timedelta
from pathlib import Path

OUT = Path(sys.argv[1])
START, END = date(2026, 3, 1), date(2026, 11, 30)


def days():
    d = START
    while d <= END:
        yield d
        d += timedelta(days=1)


def clamp_day(y, m, dom):
    return min(dom, calendar.monthrange(y, m)[1])


def build(s, seed, factor=1.0):
    rnd = random.Random(seed)
    rows = []
    for d in days():
        last = calendar.monthrange(d.year, d.month)[1]
        # income
        for name, doms, amt, jit in s["income"]:
            for dom in doms:
                target = last if dom == "last" else clamp_day(d.year, d.month, dom)
                if d.day == target:
                    rows.append((d, name, round(amt + rnd.uniform(-jit, jit), 2)))
        # fixed bills
        for name, dom, amt, jit in s["bills"]:
            if d.day == clamp_day(d.year, d.month, dom):
                rows.append((d, name, -round(amt + rnd.uniform(-jit, jit), 2)))
        # irregular income (gig payouts etc.)
        for name, p, lo, hi in s.get("irregular_income", []):
            if rnd.random() < p:
                rows.append((d, name, round(rnd.uniform(lo, hi), 2)))
        # variable spending
        for name, p, lo, hi in s["spend"]:
            if rnd.random() < p:
                rows.append((d, name, -round(rnd.uniform(lo, hi) * factor, 2)))
    for d, name, amt in s.get("one_offs", []):
        rows.append((d, name, amt))
    rows.sort(key=lambda r: (r[0], -r[2] if r[2] > 0 and "PAYROLL" in r[1] else 0))
    # stable order: rent/bills first on a day like the original; income stays where it falls
    bal = s["opening_balance"]
    fee_days = set()
    out = ["date,description,amount,balance"]
    for d, name, amt in rows:
        bal = round(bal + amt, 2)
        if s.get("overdraft_fee") and bal < 0 and amt < 0 and d not in fee_days:
            fee_days.add(d)
            out.append(f"{d},{name},{amt},{bal}")
            bal = round(bal - 35.0, 2)
            out.append(f"{d},OVERDRAFT FEE,-35.0,{bal}")
            continue
        out.append(f"{d},{name},{amt},{bal}")
    return "\n".join(out) + "\n", bal


S = {}

# LOW: well-paid engineer, steady semi-monthly pay, modest rent, growing buffer.
S["low"] = dict(
    target_end=14000,
    opening_balance=6200.0,
    income=[("NORTHWIND SOFTWARE PAYROLL", [15, "last"], 3420.0, 25)],
    bills=[("LAKESIDE LOFTS RENT", 1, 1650.0, 0), ("INDEX FUND AUTO INVEST", 3, 500.0, 0),
           ("CITY ELECTRIC UTILITY", 6, 70.0, 20), ("FIBERLINK INTERNET", 8, 65.0, 0),
           ("IRONWORKS GYM MEMBERSHIP", 12, 49.0, 0), ("STREAMBOX SUBSCRIPTION", 14, 15.49, 0),
           ("MOBILE WIRELESS", 18, 60.0, 0), ("SAFEGUARD RENTERS INSURANCE", 22, 18.5, 0)],
    spend=[("WHOLE HARVEST MARKET", 0.22, 35, 120), ("BEAN THERE COFFEE", 0.30, 4, 9),
           ("SUSHI GARDEN", 0.08, 25, 70), ("METRO TRANSIT CARD", 0.06, 20, 40),
           ("ONLINE RETAILER", 0.08, 15, 90), ("RIDESHARE TRIP", 0.06, 10, 30),
           ("BOOKSHOP", 0.03, 12, 45), ("CINEMA TICKETS", 0.03, 12, 30)],
    one_offs=[(date(2026, 6, 20), "AIRLINE TICKET", -480.0), (date(2026, 9, 12), "ELECTRONICS STORE", -899.0)],
)

# MEDIUM: early-career analyst, rent ~45% of take-home, thin-but-positive buffer.
S["medium"] = dict(
    target_end=5200,
    opening_balance=2100.0,
    income=[("HARBORVIEW HEALTH PAYROLL", [15, "last"], 1760.0, 20)],
    bills=[("PINECREST APARTMENTS RENT", 1, 1500.0, 0), ("STUDENT LOAN SERVICER", 5, 280.0, 0),
           ("CITY ELECTRIC UTILITY", 6, 85.0, 25), ("FASTNET INTERNET", 8, 70.0, 0),
           ("AUTO LOAN PAYMENT", 10, 340.0, 0), ("MUSIC STREAM SUBSCRIPTION", 14, 10.99, 0),
           ("MOBILE WIRELESS", 18, 55.0, 0), ("SECURE AUTO INSURANCE", 25, 145.0, 0)],
    spend=[("FRESHMART GROCERY", 0.30, 25, 95), ("QUICKFUEL GAS STATION", 0.22, 25, 55),
           ("DOWNTOWN CAFE", 0.20, 4, 18), ("TACO STAND", 0.10, 8, 25),
           ("ONLINE RETAILER", 0.07, 15, 80), ("CITY PHARMACY", 0.03, 5, 30),
           ("TARGETED HOME STORE", 0.05, 15, 60)],
    one_offs=[(date(2026, 7, 18), "CAR REPAIR SHOP", -620.0), (date(2026, 10, 9), "VET CLINIC", -310.0)],
)

# HIGH: paid once a month at month-end; rent, car and card payments hit early; balance sags mid-month.
S["high"] = dict(
    target_end=4500,
    opening_balance=900.0,
    income=[("SUMMIT LOGISTICS PAYROLL", [15, "last"], 1825.0, 20)],
    bills=[("OAKWOOD TERRACE RENT", 1, 1395.0, 0), ("CREDIT CARD PAYMENT", 4, 250.0, 40),
           ("CITY ELECTRIC UTILITY", 6, 95.0, 25), ("FASTNET INTERNET", 8, 75.0, 0),
           ("AUTO LOAN PAYMENT", 10, 380.0, 0), ("BNPL INSTALLMENT", 12, 89.0, 0),
           ("STREAMBOX SUBSCRIPTION", 14, 15.49, 0), ("MOBILE WIRELESS", 18, 85.0, 0),
           ("SECURE AUTO INSURANCE", 25, 165.0, 0)],
    spend=[("FRESHMART GROCERY", 0.28, 30, 110), ("QUICKFUEL GAS STATION", 0.25, 30, 65),
           ("BURGER BARN", 0.18, 8, 30), ("PIZZA CORNER", 0.12, 12, 40),
           ("ONLINE RETAILER", 0.08, 20, 110), ("DOWNTOWN CAFE", 0.15, 4, 15),
           ("CONVENIENCE MART", 0.10, 5, 20)],
    one_offs=[(date(2026, 8, 21), "URGENT CARE CLINIC", -260.0)],
)

# CRITICAL: gig worker with irregular payouts, high fixed costs, payday loans, overdrafts.
S["critical"] = dict(
    target_end=260,
    opening_balance=1400.0,
    overdraft_fee=True,
    income=[],
    irregular_income=[("RIDESHARE DRIVER PAYOUT", 0.50, 90, 260), ("FOOD DELIVERY PAYOUT", 0.15, 40, 140)],
    bills=[("RIVERBEND APARTMENTS RENT", 1, 1150.0, 0), ("CAR LEASE PAYMENT", 7, 310.0, 0),
           ("CITY ELECTRIC UTILITY", 6, 110.0, 30), ("FASTNET INTERNET", 8, 70.0, 0),
           ("CASHNOW PAYDAY LOAN REPAY", 15, 150.0, 0), ("MOBILE WIRELESS", 18, 75.0, 0),
           ("SECURE AUTO INSURANCE", 25, 190.0, 0)],
    spend=[("QUICKFUEL GAS STATION", 0.55, 25, 60), ("FRESHMART GROCERY", 0.22, 20, 85),
           ("BURGER BARN", 0.20, 8, 25), ("CONVENIENCE MART", 0.25, 4, 18),
           ("ONLINE RETAILER", 0.05, 20, 90), ("CAR WASH", 0.04, 10, 20)],
)

# CRITICAL (alternate) / or HIGH-to-CRITICAL: retail worker, biweekly-ish pay, already near zero.
S["critical_overdraft"] = dict(
    target_end=140,
    opening_balance=1100.0,
    overdraft_fee=True,
    income=[("VALUEMART STORES PAYROLL", [14, 28], 1320.0, 60)],
    bills=[("SUNSET VILLAGE RENT", 1, 1050.0, 0), ("CREDIT CARD MINIMUM PAYMENT", 3, 95.0, 0),
           ("CITY ELECTRIC UTILITY", 6, 105.0, 30), ("FASTNET INTERNET", 8, 65.0, 0),
           ("RENT-TO-OWN FURNITURE", 9, 80.0, 0), ("MEDICAL BILL PAYMENT PLAN", 12, 90.0, 0),
           ("MOBILE WIRELESS", 18, 70.0, 0), ("SECURE AUTO INSURANCE", 25, 155.0, 0)],
    spend=[("FRESHMART GROCERY", 0.30, 25, 90), ("QUICKFUEL GAS STATION", 0.25, 20, 50),
           ("BURGER BARN", 0.20, 7, 22), ("CONVENIENCE MART", 0.22, 4, 16),
           ("DOLLAR DEPOT", 0.10, 5, 25), ("ONLINE RETAILER", 0.04, 15, 60)],
)

# STUDENT: graduate student, part-time campus job + monthly stipend, shared rent, tuition installments.
S["student"] = dict(
    target_end=2300,
    opening_balance=1800.0,
    income=[("UNIVERSITY STIPEND DEPOSIT", [1], 1400.0, 0), ("CAMPUS JOBS PAYROLL", [15, "last"], 520.0, 60)],
    bills=[("COLLEGE PARK SHARED HOUSING RENT", 2, 825.0, 0), ("TUITION INSTALLMENT PLAN", 5, 310.0, 0),
           ("CITY ELECTRIC UTILITY", 6, 45.0, 15), ("MOBILE WIRELESS", 18, 40.0, 0),
           ("STUDENT HEALTH INSURANCE", 20, 95.0, 0), ("CLOUD STORAGE SUBSCRIPTION", 22, 2.99, 0),
           ("MUSIC STREAM SUBSCRIPTION", 14, 5.99, 0)],
    spend=[("CAMPUS DINING HALL", 0.30, 6, 14), ("FRESHMART GROCERY", 0.18, 15, 60),
           ("CAMPUS BOOKSTORE", 0.04, 20, 120), ("BUS PASS RELOAD", 0.04, 15, 30),
           ("DOWNTOWN CAFE", 0.25, 3, 8), ("NOODLE BAR", 0.08, 8, 20),
           ("ONLINE RETAILER", 0.05, 10, 60), ("CITY PHARMACY", 0.02, 5, 25)],
    one_offs=[(date(2026, 8, 20), "SEMESTER LAB FEE", -450.0), (date(2026, 8, 22), "LAPTOP REPAIR", -280.0)],
)

# FAMILY: two earners, mortgage, daycare and two car payments; large fixed costs, small cushion.
S["family"] = dict(
    target_end=7800,
    opening_balance=6500.0,
    income=[("CRESTLINE BANK PAYROLL", [15, "last"], 2650.0, 20), ("RIVERSIDE SCHOOL DISTRICT PAY", ["last"], 3900.0, 10)],
    bills=[("HOMESTEAD MORTGAGE PAYMENT", 1, 2350.0, 0), ("LITTLE SPROUTS DAYCARE", 3, 1180.0, 0),
           ("CITY ELECTRIC UTILITY", 6, 160.0, 40), ("CITY WATER & SEWER", 9, 85.0, 15),
           ("FASTNET INTERNET", 8, 80.0, 0), ("AUTO LOAN PAYMENT", 10, 420.0, 0),
           ("MINIVAN LOAN PAYMENT", 12, 515.0, 0), ("FAMILY MOBILE PLAN", 18, 140.0, 0),
           ("SECURE AUTO INSURANCE", 25, 230.0, 0), ("LIFE INSURANCE PREMIUM", 27, 65.0, 0),
           ("STREAMBOX SUBSCRIPTION", 14, 22.99, 0)],
    spend=[("FRESHMART GROCERY", 0.45, 40, 180), ("QUICKFUEL GAS STATION", 0.35, 30, 70),
           ("KIDS CORNER CLOTHING", 0.05, 20, 90), ("PIZZA CORNER", 0.10, 20, 55),
           ("TARGETED HOME STORE", 0.10, 20, 120), ("CITY PHARMACY", 0.06, 8, 45),
           ("PEDIATRIC CLINIC COPAY", 0.02, 30, 60), ("ONLINE RETAILER", 0.10, 15, 110)],
    one_offs=[(date(2026, 8, 10), "BACK TO SCHOOL SUPPLIES", -340.0), (date(2026, 11, 26), "HOLIDAY GROCERY RUN", -260.0)],
)

if __name__ == "__main__":
    which = sys.argv[2:] or list(S)
    for i, k in enumerate(which):
        seed = 100 + list(S).index(k)
        f = 1.0
        if "target_end" in S[k]:
            lo_f, hi_f = 0.05, 5.0
            for _ in range(60):
                f = (lo_f + hi_f) / 2
                _, b = build(S[k], seed, f)
                lo_f, hi_f = (f, hi_f) if b > S[k]["target_end"] else (lo_f, f)
        text, bal = build(S[k], seed, f)
        print(k, "spend factor", round(f, 3))
        (OUT / f"transactions_risk_{k}.csv").write_text(text)
        print(k, "ending balance", bal, "rows", text.count("\n") - 1)

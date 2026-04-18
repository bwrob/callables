import random
import QuantLib as ql
from src.config import PortfolioConfig, Frequency

def get_ql_frequency(freq: Frequency):
    if freq == Frequency.ANNUAL:
        return ql.Annual
    elif freq == Frequency.SEMIANNUAL:
        return ql.Semiannual
    elif freq == Frequency.QUARTERLY:
        return ql.Quarterly
    return ql.Annual

def generate_random_portfolio(config: PortfolioConfig, calc_date: ql.Date, calendar, day_count, scenarios, ql_steps=200):
    random.seed(config.seed)
    bonds = []

    frequencies = [get_ql_frequency(f) for f in config.frequencies]

    for _ in range(config.n_bonds):
        scenario = random.choice(scenarios)
        hw_ql_model = ql.HullWhite(scenario["curve"], scenario["a"], float(scenario["sigma"]))
        
        # Use provided ql_steps for the tree engine
        engine = ql.TreeCallableFixedRateBondEngine(hw_ql_model, ql_steps)

        issue_date = calc_date - ql.Period(random.randint(0, 10), ql.Years)
        # Pathological: 50 to 100 year maturities
        maturity_date = calc_date + ql.Period(random.randint(50, 100), ql.Years)

        # Pathological: High yield vs Zero
        coupon_rate = random.choice([0.0, 0.12])
        freq = ql.Annual

        schedule = ql.Schedule(
            issue_date,
            maturity_date,
            ql.Period(freq),
            calendar,
            ql.ModifiedFollowing,
            ql.ModifiedFollowing,
            ql.DateGeneration.Backward,
            False,
        )

        call_schedule = ql.CallabilitySchedule()
        # Pathological: Deep In-The-Money calls to force early exercise logic
        call_strike = 80.0 

        for j in range(1, len(schedule) - 1):
            coupon_date = schedule[j]
            # Snap calls to coupons to reuse the previous Nightmare logic
            call_date = calendar.advance(coupon_date, -2, ql.Days)

            if call_date > calc_date and random.random() < 0.5:
                call_schedule.append(
                    ql.Callability(
                        ql.BondPrice(float(call_strike), ql.BondPrice.Clean),
                        ql.Callability.Call,
                        call_date,
                    )
                )

        bond = ql.CallableFixedRateBond(
            0,
            100.0,
            schedule,
            [coupon_rate],
            day_count,
            ql.ModifiedFollowing,
            100.0,
            issue_date,
            call_schedule,
        )
        bond.setPricingEngine(engine)

        bond.market_curve = scenario["curve"]
        bond.hw_a = scenario["a"]
        bond.hw_sigma = scenario["sigma"]

        bonds.append(bond)
    return bonds

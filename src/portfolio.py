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

def generate_random_portfolio(config: PortfolioConfig, calc_date: ql.Date, calendar, day_count, scenarios):
    random.seed(config.seed)
    bonds = []

    frequencies = [get_ql_frequency(f) for f in config.frequencies]

    for _ in range(config.n_bonds):
        # Pick random scenario from the explicit list
        scenario = random.choice(scenarios)

        # Setup QL Engine for this bond
        hw_ql_model = ql.HullWhite(scenario["curve"], scenario["a"], float(scenario["sigma"]))
        engine = ql.TreeCallableFixedRateBondEngine(hw_ql_model, 200)

        issue_date = calc_date - ql.Period(random.randint(0, 365), ql.Days)
        maturity_date = calc_date + ql.Period(random.randint(5 * 365, 10 * 365), ql.Days)

        # Pathological: Massive coupons to amplify the error
        coupon_rate = random.uniform(0.15, 0.30)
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
        call_strike = random.uniform(100.0, 102.0)

        # Pathological: Call exactly 1 to 3 days BEFORE the massive coupon
        for j in range(1, len(schedule) - 1):
            coupon_date = schedule[j]
            call_date = calendar.advance(coupon_date, -random.randint(1, 3), ql.Days)

            if call_date > calc_date:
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

        # Store metadata for JAX engine
        bond.market_curve = scenario["curve"]
        bond.hw_a = scenario["a"]
        bond.hw_sigma = scenario["sigma"]

        bonds.append(bond)

    return bonds

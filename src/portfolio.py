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

    for i in range(config.n_bonds):
        scenario = random.choice(scenarios)
        hw_ql_model = ql.HullWhite(scenario["curve"], scenario["a"], float(scenario["sigma"]))
        engine = ql.TreeCallableFixedRateBondEngine(hw_ql_model, ql_steps)

        issue_date = calc_date - ql.Period(random.randint(0, 5), ql.Years)
        maturity_date = calc_date + ql.Period(random.randint(5, 20), ql.Years)
        
        coupon_rate = random.uniform(0.03, 0.08)
        freq = random.choice(frequencies)

        schedule = ql.Schedule(
            issue_date, maturity_date, ql.Period(freq), calendar,
            ql.ModifiedFollowing, ql.ModifiedFollowing, ql.DateGeneration.Backward, False
        )

        call_schedule = ql.CallabilitySchedule()
        call_strike = 100.0
        for j in range(1, len(schedule) - 1):
            d = schedule[j]
            if d > calc_date + ql.Period(1, ql.Years):
                call_schedule.append(
                    ql.Callability(ql.BondPrice(float(call_strike), ql.BondPrice.Clean), ql.Callability.Call, d)
                )

        bond = ql.CallableFixedRateBond(
            0, 100.0, schedule, [coupon_rate], day_count, ql.ModifiedFollowing, 100.0, issue_date, call_schedule
        )
        bond.setPricingEngine(engine)
        
        # MtM Calibration: Find spread such that NPV = 100
        # We use QL's OAS function
        try:
            target_price = 100.0
            oas = bond.OAS(target_price, scenario["curve"], day_count, ql.Continuous, ql.NoFrequency, calc_date)
        except:
            oas = 0.0
            
        bond.pricing_scenario = scenario
        bond.market_curve = scenario["curve"]
        bond.oas_spread = oas
        bond.base_scenario = scenario
        bonds.append(bond)
        
    return bonds

def generate_shock_scenarios(base_scenarios, n_shocks=100):
    all_shocked_scenarios = []
    for base in base_scenarios:
        for i in range(n_shocks):
            # Parallel shift shock: -100bps to +100bps
            shock = (i - (n_shocks/2)) * 0.0002 # 2bps increments
            
            # Create a shocked curve
            curve = base["curve"].currentLink()
            # In QL, we can use SimpleQuote for the spread
            spread_quote = ql.SimpleQuote(shock)
            shocked_yts = ql.ZeroSpreadedTermStructure(base["curve"], ql.QuoteHandle(spread_quote))
            
            all_shocked_scenarios.append({
                "name": f"{base['name']}_Shock_{i}",
                "curve": ql.YieldTermStructureHandle(shocked_yts),
                "a": base["a"],
                "sigma": base["sigma"],
                "base_name": base["name"]
            })
    return all_shocked_scenarios

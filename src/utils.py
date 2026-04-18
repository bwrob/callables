import QuantLib as ql
from datetime import datetime

def str_to_ql_date(date_str: str) -> ql.Date:
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    return ql.Date(dt.day, dt.month, dt.year)

def parse_period(p_str: str) -> ql.Period:
    unit_map = {"M": ql.Months, "Y": ql.Years, "W": ql.Weeks, "D": ql.Days}
    num = int(p_str[:-1])
    unit = unit_map[p_str[-1].upper()]
    return ql.Period(num, unit)

def get_market_data(market_config, calc_date: ql.Date):
    calendar = ql.UnitedStates(ql.UnitedStates.GovernmentBond)
    day_count = ql.Actual360()
    
    scenarios = []
    for s_conf in market_config.scenarios:
        # Build curve from pillars
        pillar_dates = [calc_date + parse_period(p) for p in s_conf.pillars]
        
        yts = ql.ZeroCurve(
            [calc_date] + pillar_dates,
            [s_conf.rates[0]] + s_conf.rates,
            day_count,
            calendar,
            ql.Linear(),
            ql.Continuous,
            ql.Annual,
        )
        yts.enableExtrapolation()
        
        scenarios.append({
            "name": s_conf.name,
            "curve": ql.YieldTermStructureHandle(yts),
            "a": s_conf.a,
            "sigma": s_conf.sigma
        })
        
    return scenarios, calendar, day_count

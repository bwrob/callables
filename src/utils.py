import QuantLib as ql
from datetime import datetime
import numpy as np

def str_to_ql_date(date_str: str) -> ql.Date:
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    return ql.Date(dt.day, dt.month, dt.year)

def parse_period(p_str: str) -> ql.Period:
    unit_map = {"M": ql.Months, "Y": ql.Years, "W": ql.Weeks, "D": ql.Days}
    num = int(p_str[:-1])
    unit = unit_map[p_str[-1].upper()]
    return ql.Period(num, unit)

def expand_piecewise_param(param_config, grid_times: np.ndarray, default_val: float) -> np.ndarray:
    if isinstance(param_config, (float, int)):
        return np.full(len(grid_times), float(param_config))
    
    # Sort and convert piecewise terms to (time, value)
    ref_date = ql.Date(1, 1, 2026)
    thresholds = []
    for p in param_config:
        t = ql.Actual360().yearFraction(ref_date, ref_date + parse_period(p.up_to))
        thresholds.append((t, p.value))
    
    thresholds.sort()
    
    grid_vals = []
    for gt in grid_times:
        matched = False
        for t, val in thresholds:
            if gt <= t:
                grid_vals.append(val)
                matched = True
                break
        if not matched:
            grid_vals.append(thresholds[-1][1])
            
    return np.array(grid_vals)

def get_market_data(market_config, calc_date: ql.Date):
    calendar = ql.UnitedStates(ql.UnitedStates.GovernmentBond)
    day_count = ql.Actual360()
    
    scenarios = []
    for s_conf in market_config.scenarios:
        pillar_dates = [calc_date + parse_period(p) for p in s_conf.pillars]
        yts = ql.ZeroCurve([calc_date] + pillar_dates, [s_conf.rates[0]] + s_conf.rates, day_count, calendar, ql.Linear(), ql.Continuous, ql.Annual)
        yts.enableExtrapolation()
        
        scenarios.append({
            "name": s_conf.name,
            "curve": ql.YieldTermStructureHandle(yts),
            "a_conf": s_conf.a,
            "sigma_conf": s_conf.sigma,
            # For QL comparison, we use the average value
            "a": s_conf.a if isinstance(s_conf.a, (float, int)) else np.mean([p.value for p in s_conf.a]),
            "sigma": s_conf.sigma if isinstance(s_conf.sigma, (float, int)) else np.mean([p.value for p in s_conf.sigma])
        })
        
    return scenarios, calendar, day_count

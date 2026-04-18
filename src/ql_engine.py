import QuantLib as ql
import numpy as np

def extract_portfolio_grids(bonds, calc_date, target_steps=720):
    max_maturity = max(b.maturityDate() for b in bonds)
    total_days = max_maturity - calc_date

    grid_dates = [
        calc_date + ql.Period(int(i * total_days / target_steps), ql.Days)
        for i in range(target_steps + 1)
    ]
    grid_serials = np.array([d.serialNumber() for d in grid_dates])

    N_bonds = len(bonds)
    dt_grid = np.zeros(target_steps)
    pre_coupon_grids = np.zeros((target_steps + 1, N_bonds))
    post_coupon_grids = np.zeros((target_steps + 1, N_bonds))
    call_grids = np.full((target_steps + 1, N_bonds), np.inf)

    # Scenarios (Unique model/curve sets)
    scenarios_list = []
    scenario_map = {}
    
    # Store per-bond data in sorted order later
    bond_to_scenario_idx = []
    for b in bonds:
        # Key includes curve ID, a, and sigma
        key = (id(b.market_curve), b.hw_a if hasattr(b, 'hw_a') else b.base_scenario['a'], 
               b.hw_sigma if hasattr(b, 'hw_sigma') else b.base_scenario['sigma'])
        if key not in scenario_map:
            scenario_map[key] = len(scenarios_list)
            scenarios_list.append({
                "curve": b.market_curve.currentLink() if hasattr(b, 'market_curve') else b.base_scenario['curve'].currentLink(),
                "a": b.hw_a if hasattr(b, 'hw_a') else b.base_scenario['a'],
                "sigma": b.hw_sigma if hasattr(b, 'hw_sigma') else b.base_scenario['sigma'],
                "bond_indices": []
            })
        scenarios_list[scenario_map[key]]["bond_indices"].append(len(bond_to_scenario_idx))
        bond_to_scenario_idx.append(scenario_map[key])

    sorted_bond_indices = []
    scenario_block_sizes = []
    for s in scenarios_list:
        sorted_bond_indices.extend(s["bond_indices"])
        scenario_block_sizes.append(len(s["bond_indices"]))

    N_scenarios = len(scenarios_list)
    df_target_grids = np.zeros((N_scenarios, target_steps))
    a_vec = np.array([s["a"] for s in scenarios_list])
    sigma_vec = np.array([s["sigma"] for s in scenarios_list])
    
    # Extract grid and scenario curves
    for s_idx, s in enumerate(scenarios_list):
        curve = s["curve"]
        if s_idx == 0:
            day_count = curve.dayCounter()
            for i in range(target_steps):
                dt_grid[i] = day_count.yearFraction(grid_dates[i], grid_dates[i + 1])
        for i in range(target_steps):
            df_target_grids[s_idx, i] = curve.discount(grid_dates[i+1])

    # Extract Bond Spreads
    all_spreads = np.array([b.oas_spread for b in bonds])
    sorted_spreads = all_spreads[sorted_bond_indices]

    # Extract Bond-Specific Cashflows in sorted order
    for new_b_idx, old_b_idx in enumerate(sorted_bond_indices):
        bond = bonds[old_b_idx]
        curve = bond.market_curve.currentLink() if hasattr(bond, 'market_curve') else bond.base_scenario['curve'].currentLink()
        settlement = bond.settlementDate(calc_date)

        coupon_indices_by_date = {}
        for cf in bond.cashflows():
            if cf.date() > settlement:
                idx = np.argmin(np.abs(grid_serials - cf.date().serialNumber()))
                if idx == 0: idx = 1
                coupon_indices_by_date[cf.date().serialNumber()] = idx
                exact_df = curve.discount(cf.date())
                node_df = curve.discount(grid_dates[idx])
                post_coupon_grids[idx, new_b_idx] += cf.amount() * (exact_df / node_df)

        for call in bond.callability():
            if call.date() > settlement:
                call_serial = call.date().serialNumber()
                idx = np.argmin(np.abs(grid_serials - call_serial))
                if idx == 0: idx = 1
                for cpn_serial, cpn_idx in coupon_indices_by_date.items():
                    if 0 <= (cpn_serial - call_serial) <= 7:
                        idx = cpn_idx
                        if call_serial < cpn_serial:
                            pre_coupon_grids[idx, new_b_idx] += post_coupon_grids[idx, new_b_idx]
                            post_coupon_grids[idx, new_b_idx] = 0.0
                        break

                dirty_strike = call.price().amount() + bond.accruedAmount(call.date())
                exact_df = curve.discount(call.date())
                node_df = curve.discount(grid_dates[idx])
                call_grids[idx, new_b_idx] = min(call_grids[idx, new_b_idx], dirty_strike * (exact_df / node_df))

    return dt_grid, df_target_grids, a_vec, sigma_vec, np.array(scenario_block_sizes), sorted_spreads, pre_coupon_grids, post_coupon_grids, call_grids, sorted_bond_indices

def get_ql_prices(bonds):
    prices = []
    for b in bonds:
        # Reconstruct the model with the spread handled by a Spreaded TS
        yts = b.base_scenario["curve"]
        spread_quote = ql.SimpleQuote(b.oas_spread)
        # Use curve of the bond (which might be the shock curve if we set it in main)
        yts_to_spread = b.market_curve
        spreaded_yts = ql.ZeroSpreadedTermStructure(yts_to_spread, ql.QuoteHandle(spread_quote))
        
        hw_model = ql.HullWhite(ql.YieldTermStructureHandle(spreaded_yts), b.base_scenario["a"], b.base_scenario["sigma"])
        new_engine = ql.TreeCallableFixedRateBondEngine(hw_model, 200) # Parity
        
        # Backup old engine if any
        # SWIG doesn't expose getting the engine easily, so we just set and clear
        b.setPricingEngine(new_engine)
        prices.append(b.NPV())
        
    return prices

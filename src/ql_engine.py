import QuantLib as ql
import numpy as np

def extract_portfolio_grids(bonds, calc_date, target_steps=720):
    max_maturity = max(b.maturityDate() for b in bonds)
    total_days = max_maturity - calc_date

    # 1. Build uniform dates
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

    # 2. Identify Unique Scenarios (Curve + a + sigma)
    scenarios = []
    bond_scenarios = []
    scenario_map = {}

    for b_idx, bond in enumerate(bonds):
        key = (id(bond.market_curve), bond.hw_a, bond.hw_sigma)
        if key not in scenario_map:
            scenario_map[key] = len(scenarios)
            scenarios.append({
                "curve": bond.market_curve.currentLink(),
                "a": bond.hw_a,
                "sigma": bond.hw_sigma,
                "bond_indices": []
            })
        scenario_id = scenario_map[key]
        scenarios[scenario_id]["bond_indices"].append(b_idx)

    # 3. Reorder everything so bonds in the same scenario are contiguous
    sorted_bond_indices = []
    scenario_block_sizes = []
    for s in scenarios:
        sorted_bond_indices.extend(s["bond_indices"])
        scenario_block_sizes.append(len(s["bond_indices"]))
    
    # Map back to JAX-ready sorted order
    N_scenarios = len(scenarios)
    df_target_grids = np.zeros((N_scenarios, target_steps))
    a_vec = np.array([s["a"] for s in scenarios])
    sigma_vec = np.array([s["sigma"] for s in scenarios])
    
    for s_idx, s in enumerate(scenarios):
        curve = s["curve"]
        if s_idx == 0:
            day_count = curve.dayCounter()
            for i in range(target_steps):
                dt_grid[i] = day_count.yearFraction(grid_dates[i], grid_dates[i + 1])
        for i in range(target_steps):
            df_target_grids[s_idx, i] = curve.discount(grid_dates[i+1])

    # 4. Extract Bond-Specific Cashflows in sorted order
    for new_b_idx, old_b_idx in enumerate(sorted_bond_indices):
        bond = bonds[old_b_idx]
        curve = bond.market_curve.currentLink()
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

    return dt_grid, df_target_grids, a_vec, sigma_vec, np.array(scenario_block_sizes), pre_coupon_grids, post_coupon_grids, call_grids, sorted_bond_indices

def get_ql_prices(bonds):
    return [b.NPV() for b in bonds]

import time
import math
import numpy as np
import jax.numpy as jnp
import jax
import QuantLib as ql
from rich.console import Console
from rich.table import Table

from src.config import AppConfig
from src.utils import str_to_ql_date, get_market_data, expand_piecewise_param
from src.portfolio import generate_random_portfolio, generate_shock_scenarios
from src.ql_engine import extract_portfolio_grids, get_ql_prices
from src.jax_engine import get_jax_risk_engine_jit

def run_pnl_benchmark(config_path: str = "configs/default_config.json"):
    console = Console()
    config = AppConfig.from_json(config_path)
    if config.engine.enable_x64:
        jax.config.update("jax_enable_x64", True)

    calc_date = str_to_ql_date(config.market.calc_date)
    ql.Settings.instance().evaluationDate = calc_date
    
    base_scenarios, calendar, day_count = get_market_data(config.market, calc_date)

    console.print(f"[bold blue]--- MtM Calibration (QL): {config.portfolio.n_bonds} Bonds ---[/bold blue]")
    bonds = generate_random_portfolio(config.portfolio, calc_date, calendar, day_count, base_scenarios, ql_steps=config.engine.ql_tree_steps)
    
    console.print(f"[bold blue]--- Generating Shocks ---[/bold blue]")
    shock_scenarios = generate_shock_scenarios(base_scenarios, n_shocks=10)
    
    # 1. JAX Massive Batch Pricing
    console.print(f"[bold green]--- JAX: Extracting Grids ---[/bold green]")
    dt_np, df_grids_np, a_scens_base, sigma_scens_base, block_sizes, spreads_np, pre_cpn_np, post_cpn_np, call_np, sorted_indices = extract_portfolio_grids(
        bonds, calc_date, target_steps=config.engine.ql_tree_steps
    )
    
    # Pre-calculate all shock curve DFs and parameters
    target_steps = config.engine.ql_tree_steps
    max_mat = max(b.maturityDate() for b in bonds)
    grid_dates = [calc_date + ql.Period(int(i * (max_mat - calc_date) / target_steps), ql.Days) for i in range(target_steps+1)]
    grid_times = np.array([ql.Actual360().yearFraction(calc_date, d) for d in grid_dates[1:]])

    df_shocks = []
    a_shocks_grids = []
    sigma_shocks_grids = []
    for shock in shock_scenarios:
        curve = shock["curve"].currentLink()
        df_shocks.append([curve.discount(d) for d in grid_dates[1:]])
        # Expand piecewise params for JAX
        a_grid = expand_piecewise_param(shock["a_conf"] if "a_conf" in shock else shock["a"], grid_times, default_val=0.05)
        s_grid = expand_piecewise_param(shock["sigma_conf"] if "sigma_conf" in shock else shock["sigma"], grid_times, default_val=0.015)
        a_shocks_grids.append(a_grid)
        sigma_shocks_grids.append(s_grid)
        
    df_shocks_j_all = jnp.array(df_shocks)
    a_shocks_j_all = jnp.array(a_shocks_grids).T # (steps, N_shocks)
    sigma_shocks_j_all = jnp.array(sigma_shocks_grids).T # (steps, N_shocks)
    
    # J calibration
    J_scenarios = [int(math.ceil(0.184 / (s["a"] * np.mean(dt_np)))) for s in base_scenarios]
    J = max(50, min(max(J_scenarios), 200))
    risk_engine = get_jax_risk_engine_jit()

    # --- COMPILATION PHASE ---
    console.print("[bold yellow]JAX: Compiling XLA Kernels...[/bold yellow]")
    t_comp_start = time.perf_counter()
    dummy_batch_df = df_shocks_j_all[:1]
    dummy_batch_a = a_shocks_j_all[:, :1]
    dummy_batch_s = sigma_shocks_j_all[:, :1]
    risk_engine(
        dummy_batch_a, dummy_batch_s, tuple(block_sizes), jnp.array(spreads_np), 
        J, jnp.array(dt_np), dummy_batch_df, 
        jnp.array(pre_cpn_np), jnp.array(post_cpn_np), jnp.array(call_np)
    ).block_until_ready()
    comp_time = time.perf_counter() - t_comp_start
    console.print(f"Compilation Time: {comp_time:.2f}s")

    # --- PRODUCTION PHASE ---
    console.print(f"[bold green]JAX: Pricing {len(shock_scenarios)} Shocks x {len(bonds)} Bonds (Piecewise-Constant)[/bold green]")
    t_exec_start = time.perf_counter()
    
    batch_size = 10
    all_jax_prices = []
    for i in range(0, len(shock_scenarios), batch_size):
        df_batch = df_shocks_j_all[i : i + batch_size]
        a_batch = a_shocks_j_all[:, i : i + batch_size]
        sigma_batch = sigma_shocks_j_all[:, i : i + batch_size]
        
        prices_batch = risk_engine(
            a_batch, sigma_batch, tuple(block_sizes), jnp.array(spreads_np), 
            J, jnp.array(dt_np), df_batch, 
            jnp.array(pre_cpn_np), jnp.array(post_cpn_np), jnp.array(call_np)
        )
        all_jax_prices.append(np.array(prices_batch))
        
    jax_prices_matrix = np.concatenate(all_jax_prices, axis=0)
    exec_time = time.perf_counter() - t_exec_start
    console.print(f"JAX Execution Time: {exec_time:.4f}s")

    # 2. QuantLib Sequential Pricing (10% subset)
    n_subset = len(bonds) // 10
    ql_bonds_subset = bonds[:n_subset]
    console.print(f"[bold green]--- QL: Pricing {len(shock_scenarios)} Shocks x {len(ql_bonds_subset)} Bonds ---[/bold green]")
    t0_ql = time.perf_counter()
    pnl_diffs = []
    
    jax_subset_indices = []
    for i in range(n_subset):
        jax_subset_indices.append(sorted_indices.index(i))

    for s_idx, shock in enumerate(shock_scenarios):
        for b in ql_bonds_subset:
            b.market_curve = shock["curve"]
        ql_prices_shock = get_ql_prices(ql_bonds_subset)
        ql_pnl = np.array(ql_prices_shock) - 100.0
        jax_pnl = jax_prices_matrix[s_idx, jax_subset_indices] - 100.0
        pnl_diffs.extend(np.abs(ql_pnl - jax_pnl))
        
    ql_time = time.perf_counter() - t0_ql
    console.print(f"QL Subset Time: {ql_time:.4f}s")
    
    # 3. Stats
    pnl_diffs = np.array(pnl_diffs)
    max_diff = np.max(pnl_diffs)
    mean_diff = np.mean(pnl_diffs)
    estimated_ql_full = (ql_time / len(ql_bonds_subset)) * len(bonds)

    stats_table = Table(title="Massive Piecewise-Constant PnL Results")
    stats_table.add_column("Statistic", style="cyan")
    stats_table.add_column("Value", justify="right", style="magenta")
    stats_table.add_row("Max PnL Difference", f"${max_diff:.6f}")
    stats_table.add_row("Mean PnL Difference", f"${mean_diff:.6f}")
    stats_table.add_row("Total Valuation Tasks", f"{len(bonds) * len(shock_scenarios):,}")
    stats_table.add_row("JAX Execution (Full Portfolio)", f"{exec_time:.4f}s")
    stats_table.add_row("Estimated QL (Full Portfolio)", f"{estimated_ql_full:.2f}s")
    
    console.print("\n")
    console.print(stats_table)
    
    speedup = estimated_ql_full / exec_time
    console.print(f"[bold magenta]PnL Production Speedup: {speedup:.1f}x[/bold magenta]")
    
    if max_diff < 0.01:
        console.print("[bold green]SUCCESS: PnL Difference is under 1 cent![/bold green]")
    else:
        console.print("[bold red]FAILED: PnL Difference is over 1 cent.[/bold red]")

if __name__ == "__main__":
    run_pnl_benchmark()

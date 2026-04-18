import time
import math
import numpy as np
import jax.numpy as jnp
import jax
import QuantLib as ql
from rich.console import Console
from rich.table import Table

from src.config import AppConfig
from src.utils import str_to_ql_date, get_market_data
from src.portfolio import generate_random_portfolio
from src.ql_engine import extract_portfolio_grids, get_ql_prices
from src.jax_engine import get_jax_engine_jit

def run_benchmark(config_path: str = "configs/default_config.json"):
    console = Console()
    config = AppConfig.from_json(config_path)
    
    if config.engine.enable_x64:
        jax.config.update("jax_enable_x64", True)

    calc_date = str_to_ql_date(config.market.calc_date)
    ql.Settings.instance().evaluationDate = calc_date
    
    scenarios, calendar, day_count = get_market_data(config.market, calc_date)

    console.print(f"[bold blue]--- Generating Randomized Portfolio of {config.portfolio.n_bonds:,} Bonds ---[/bold blue]")
    console.print(f"Explicit Scenarios: [yellow]{', '.join([s['name'] for s in scenarios])}[/yellow]")
    
    bonds = generate_random_portfolio(config.portfolio, calc_date, calendar, day_count, scenarios, ql_steps=config.engine.jax_target_steps)

    console.print("[bold blue]--- Extracting Snapped Grids (Scenario-Optimized) ---[/bold blue]")
    t0 = time.perf_counter()
    dt_np, df_grids_np, a_scenarios, sigma_scenarios, block_sizes, pre_cpn_np, post_cpn_np, call_np, sorted_indices = extract_portfolio_grids(
        bonds, calc_date, target_steps=config.engine.jax_target_steps
    )
    extraction_time = time.perf_counter() - t0
    console.print(f"Extraction Time : {extraction_time:.4f} seconds")

    # To JAX device
    a_j = jnp.array(a_scenarios)
    sigma_j = jnp.array(sigma_scenarios)
    block_sizes_j = tuple(block_sizes) # Must be a tuple to be hashable for static_argnames
    dt_j = jnp.array(dt_np)
    df_grids_j = jnp.array(df_grids_np)
    pre_cpn_j = jnp.array(pre_cpn_np)
    post_cpn_j = jnp.array(post_cpn_np)
    call_j = jnp.array(call_np)

    # Calculate J per scenario and pick the max to satisfy all
    J_scenarios = [int(math.ceil(0.184 / (s["a"] * np.mean(dt_np)))) for s in scenarios]
    J = max(J_scenarios)
    # Challenger Fix: High-density trees (J > 200) often lead to numerical instability 
    # and underflow in the forward pass when sigma is small.
    J = max(50, min(J, 200))

    console.print(f"Engine: [yellow]{config.engine.jax_target_steps}[/yellow] Steps, J=[yellow]{J}[/yellow] (Nodes: {2*J+1})")

    console.print("\n[bold green]--- Pricing Portfolio ---[/bold green]")
    
    # QuantLib Pricing
    t0 = time.perf_counter()
    ql_prices_raw = get_ql_prices(bonds)
    t_ql = time.perf_counter() - t0
    console.print(f"QuantLib Time   : {t_ql:.4f} seconds")
    
    # Reorder QL prices to match JAX sorted order
    ql_prices = np.array(ql_prices_raw)[sorted_indices]

    # JAX Pricing
    jax_engine_jit = get_jax_engine_jit()
    
    # JAX Warmup
    jax_engine_jit(
        a_j, sigma_j, block_sizes_j, J, dt_j, df_grids_j, pre_cpn_j, post_cpn_j, call_j
    ).block_until_ready()

    t0 = time.perf_counter()
    jax_prices = jax_engine_jit(
        a_j, sigma_j, block_sizes_j, J, dt_j, df_grids_j, pre_cpn_j, post_cpn_j, call_j
    )
    jax_prices.block_until_ready()
    t_jax = time.perf_counter() - t0
    console.print(f"JAX Time        : {t_jax:.4f} seconds")

    speedup = t_ql / t_jax
    console.print(f"\n[bold magenta]Speedup: JAX is {speedup:.1f}x faster.[/bold magenta]")

    # Results Table & Statistics
    diffs = np.abs(np.array(ql_prices) - np.array(jax_prices))
    max_diff = np.max(diffs)
    mean_diff = np.mean(diffs)
    std_diff = np.std(diffs)
    percentiles = np.percentile(diffs, [50, 90, 95, 99])

    stats_table = Table(title="Pricing Error Distribution (QL vs JAX)")
    stats_table.add_column("Statistic", style="cyan")
    stats_table.add_column("Value ($)", justify="right", style="magenta")
    
    stats_table.add_row("Max Absolute Difference", f"{max_diff:.6f}")
    stats_table.add_row("Mean Absolute Difference", f"{mean_diff:.6f}")
    stats_table.add_row("Median (50th %)", f"{percentiles[0]:.6f}")
    stats_table.add_row("Standard Deviation", f"{std_diff:.6f}")
    stats_table.add_row("90th Percentile", f"{percentiles[1]:.6f}")
    stats_table.add_row("95th Percentile", f"{percentiles[2]:.6f}")
    stats_table.add_row("99th Percentile", f"{percentiles[3]:.6f}")
    
    console.print("\n")
    console.print(stats_table)

    # Sample Bond Table
    mid = config.portfolio.n_bonds // 2
    sample_table = Table(title=f"Sample Bond Results (ID: {mid})")
    sample_table.add_column("Metric", style="cyan")
    sample_table.add_column("Value", style="yellow")
    
    sample_table.add_row("Maturity Date", str(bonds[mid].maturityDate()))
    sample_table.add_row("Coupon Rate", f"{ql.as_coupon(bonds[mid].cashflows()[0]).rate() * 100:.2f}%")
    sample_table.add_row("QuantLib Price", f"${ql_prices[mid]:.4f}")
    sample_table.add_row("JAX Price", f"${float(jax_prices[mid]):.4f}")
    
    console.print(sample_table)

if __name__ == "__main__":
    import sys
    config_p = "configs/default_config.json"
    if len(sys.argv) > 1:
        config_p = sys.argv[1]
    run_benchmark(config_p)

import math
import numpy as np
import QuantLib as ql
from rich.console import Console
from rich.table import Table

from src.config import AppConfig
from src.utils import str_to_ql_date, get_market_data
from src.portfolio import generate_random_portfolio
from src.ql_engine import get_ql_prices

def find_ql_convergence(config_path: str = "configs/default_config.json", tolerance: float = 1e-7, start_steps: int = 50, step_increment: int = 50):
    console = Console()
    config = AppConfig.from_json(config_path)

    # We use a smaller portfolio for faster convergence testing
    config.portfolio.n_bonds = 10

    calc_date = str_to_ql_date(config.market.calc_date)
    ql.Settings.instance().evaluationDate = calc_date
    yts_handle, calendar, day_count = get_market_data(config.market, calc_date)

    hw_model = ql.HullWhite(yts_handle, config.hull_white.a, float(config.hull_white.sigma))

    console.print(f"[bold blue]Starting QuantLib convergence test (Tolerance: {tolerance})[/bold blue]")

    current_steps = start_steps
    prev_prices = None

    results_table = Table(title="QuantLib Convergence History")
    results_table.add_column("Steps", justify="right", style="cyan")
    results_table.add_column("Mean Price", justify="right", style="yellow")
    results_table.add_column("Max Delta", justify="right", style="magenta")

    while True:
        console.log(f"Testing [bold cyan]{current_steps}[/bold cyan] steps...")

        # Create engine with current resolution
        ql_engine = ql.TreeCallableFixedRateBondEngine(hw_model, current_steps)

        # Generate portfolio (re-seeding to ensure identical bonds each time)
        bonds = generate_random_portfolio(config.portfolio, calc_date, calendar, day_count, ql_engine)

        current_prices = np.array(get_ql_prices(bonds))
        mean_price = np.mean(current_prices)

        if prev_prices is not None:
            max_delta = np.max(np.abs(current_prices - prev_prices))
            console.log(f"  Max Delta: [magenta]{max_delta:.2e}[/magenta] | Mean Price: [yellow]{mean_price:.8f}[/yellow]")
            results_table.add_row(str(current_steps), f"{mean_price:.8f}", f"{max_delta:.2e}")

            if max_delta < tolerance:
                console.print("\n")
                console.print(results_table)
                console.print(f"\n[bold green]Converged at {current_steps} steps (Max Delta < {tolerance}).[/bold green]")
                return current_steps
        else:
            console.log(f"  Initial Mean Price: [yellow]{mean_price:.8f}[/yellow]")
            results_table.add_row(str(current_steps), f"{mean_price:.8f}", "N/A")

        prev_prices = current_prices
        current_steps += step_increment

        if current_steps > 2000:
            console.print("[bold red]Failed to converge within 2000 steps.[/bold red]")
            break

if __name__ == "__main__":
    import sys
    config_p = "configs/default_config.json"
    if len(sys.argv) > 1:
        config_p = sys.argv[1]

    final_steps = find_ql_convergence(config_p)
    if final_steps:
        print(f"Optimal ql_tree_steps: {final_steps}")

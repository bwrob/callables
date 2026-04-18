import numpy as np
import QuantLib as ql
import matplotlib.pyplot as plt
from rich.console import Console
from rich.table import Table
from rich.live import Live

from src.config import AppConfig
from src.utils import str_to_ql_date, get_market_data
from src.portfolio import generate_random_portfolio
from src.ql_engine import get_ql_prices

def visualize_ql_convergence(config_path: str = "configs/default_config.json", tolerance: float = 1e-3, start_steps: int = 20, step_increment: int = 20):
    console = Console()
    config = AppConfig.from_json(config_path)

    config.portfolio.n_bonds = 1000

    calc_date = str_to_ql_date(config.market.calc_date)
    ql.Settings.instance().evaluationDate = calc_date
    yts_handle, calendar, day_count = get_market_data(config.market, calc_date)

    hw_model = ql.HullWhite(yts_handle, config.hull_white.a, float(config.hull_white.sigma))

    console.print(f"[bold blue]Visualizing QuantLib Convergence for {config.portfolio.n_bonds} Bonds (Tolerance: {tolerance})[/bold blue]")

    # We generate bonds once, then change the engine resolution
    # Note: In QL, we must re-attach a new engine for each resolution.
    initial_bonds = generate_random_portfolio(config.portfolio, calc_date, calendar, day_count, None)

    bond_data = [{
        "bond": b,
        "id": i,
        "delta_history": [],
        "step_history": [],
        "prev_price": None,
        "converged_at": None
    } for i, b in enumerate(initial_bonds)]

    current_steps = start_steps

    progress_table = Table(title="QuantLib Convergence Progress")
    progress_table.add_column("Steps", justify="right")
    progress_table.add_column("Bonds Below Tolerance", justify="right")
    progress_table.add_column("Max Abs Delta", justify="right")

    with Live(progress_table, console=console, refresh_per_second=4):
        while current_steps <= 160:
            ql_engine = ql.TreeCallableFixedRateBondEngine(hw_model, current_steps)

            # Re-attach engine to all bonds
            for b_data in bond_data:
                b_data["bond"].setPricingEngine(ql_engine)

            # Price
            current_prices = np.array(get_ql_prices([b["bond"] for b in bond_data]))

            below_tolerance_count = 0
            all_deltas = []

            for i, b_data in enumerate(bond_data):
                price = float(current_prices[i])

                if b_data["prev_price"] is not None:
                    signed_delta = price - b_data["prev_price"]
                    abs_delta = abs(signed_delta)

                    b_data["delta_history"].append(signed_delta)
                    b_data["step_history"].append(current_steps)
                    all_deltas.append(abs_delta)

                    if abs_delta < tolerance:
                        below_tolerance_count += 1
                        if b_data["converged_at"] is None:
                            b_data["converged_at"] = current_steps

                b_data["prev_price"] = price

            max_delta = max(all_deltas) if all_deltas else 0.0
            progress_table.add_row(
                str(current_steps),
                f"{below_tolerance_count}/{len(bond_data)}",
                f"{max_delta:.2e}"
            )

            current_steps += step_increment

    # Visualization
    plt.figure(figsize=(14, 8))
    for b in bond_data:
        if b["delta_history"]:
            plt.plot(b["step_history"], b["delta_history"], marker='.', alpha=0.3, linewidth=0.5)

    plt.axhline(y=0, color='black', linestyle='-', alpha=0.8)
    plt.axhline(y=tolerance, color='r', linestyle='--', alpha=0.3, label=f'Tolerance (+/-{tolerance})')
    plt.axhline(y=-tolerance, color='r', linestyle='--', alpha=0.3)

    plt.title(f"QuantLib Pricing Convergence: Signed Generation Delta (Full Portfolio, N={len(bond_data)})")
    plt.xlabel("Tree Steps")
    plt.ylabel("Signed Price Change ($)")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)

    plot_file = "ql_convergence_signed_deltas_full_plot.png"
    plt.savefig(plot_file)
    console.print(f"\n[bold green]Convergence signed delta plot saved to {plot_file}[/bold green]")

    # Summary Table
    results_table = Table(title="Final Results (Sample 20)")
    results_table.add_column("Bond ID", style="cyan")
    results_table.add_column("First Convergence", justify="right", style="yellow")
    results_table.add_column("Final Signed Delta", justify="right", style="magenta")

    for i in range(min(20, len(bond_data))):
        b = bond_data[i]
        final_delta = b["delta_history"][-1] if b["delta_history"] else 0.0
        results_table.add_row(
            f"Bond {b['id']}",
            str(b["converged_at"] or ">1000"),
            f"{final_delta:+.2e}"
        )
    console.print(results_table)

if __name__ == "__main__":
    visualize_ql_convergence()

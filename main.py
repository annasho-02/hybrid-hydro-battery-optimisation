from pathlib import Path
import pyomo.environ as pyo

from input_data import load_cases, load_input_data, validate_time_step, load_fcr_prices
from model import build_model, solve_model
from model import build_model, solve_model, solve_dual_model
from results import (collect_results, collect_constraint_results, save_results, plot_results)


PROJECT_DIR = Path(__file__).resolve().parent


def run_case(case, batt, da):
    """Build, solve and save results for one case."""
    validate_time_step(da, case)

    if case.delta_h != 0.25:
        raise ValueError("This version requires 15-minute periods.")

    da_prices = da["price_eur_per_mwh"].tolist()

    fcr_prices = load_fcr_prices(
        PROJECT_DIR / "input_data.xlsx",
        da,
        case.include_fcr_n,
    )

    m = build_model(da_prices, batt, case, fcr_prices)
    solve_model(m)

    # Collect the original optimal operating solution
    summary, operation, inputs = collect_results(
        m, da, batt, case
    )

    # Solve a separate LP copy to obtain dual values
    dual_model = solve_dual_model(m)

    slack, duals = collect_constraint_results(m, dual_model)

    output_dir = PROJECT_DIR / "results" / case.case_name

    save_results(summary, operation, inputs, slack, duals, output_dir)
    plot_results(m, batt, case, output_dir)

    print(f"{case.case_name}: {pyo.value(m.Profit):.2f} EUR")


def main():
    """Read Excel inputs and run the selected cases."""
    batt, da = load_input_data(PROJECT_DIR / "input_data.xlsx")
    cases = load_cases(PROJECT_DIR / "cases.xlsx")

    for case in cases:
        if case.run_case:
            run_case(case, batt, da)


if __name__ == "__main__":
    main()
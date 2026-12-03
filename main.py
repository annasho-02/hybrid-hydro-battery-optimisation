from pathlib import Path
import pyomo.environ as pyo

from input_data import load_cases, load_battery_parameters, load_da_prices, validate_time_step, load_fcr_prices, load_hydro_parameters, load_inflow, load_grid_parameters, load_mfrr_data
from model import build_model, solve_model, solve_dual_model, build_hydro_model, check_mfrr_activation_bound_dual, check_export_dual
from results import collect_results, collect_constraint_results, save_results, save_hydro_results, plot_case_constraints, plot_case_operation


PROJECT_DIR = Path(__file__).resolve().parent
INPUT_FILE = PROJECT_DIR / "input_data.xlsx"
CASES_FILE = PROJECT_DIR / "cases.xlsx"
RESULTS_DIR = PROJECT_DIR / "results"

RUN_DUAL_CHECKS = False



def run_case(case, batt, da, hydro_schedule, grid, hydro, inflow):
    """Build, solve and save results for one case."""
    validate_time_step(da, case)

    if case.delta_h != 0.25:
        raise ValueError("This version requires 15-minute periods.")

    da_prices = da["price_eur_per_mwh"].tolist()

    fcr_prices, fcr_volumes = load_fcr_prices(
        INPUT_FILE,
        da,
        case.include_fcr_n,
    )

    mfrr = load_mfrr_data(
        INPUT_FILE, da, case.include_mfrr_eam
    )

    m = build_model(
        da_prices, batt, case, fcr_prices, fcr_volumes,
        hydro_schedule, grid, mfrr, hydro, inflow
    )

    solve_model(m)

    # Collect the original optimal operating solution
    summary, operation, inputs = collect_results(
        m, da, batt, case
    )

    # Solve a separate LP copy to obtain dual values
    dual_model = solve_dual_model(m)

    if RUN_DUAL_CHECKS:
        if case.case_name in {
            "DA_FCR_N_MFRR_EAM_FIXEDHYDRO",
            "DA_FCR_N_MFRR_EAM_COOPT_HYDRO",
        }:
            check_export_dual(
                dual_model,
                t=53,
                epsilon=0.001,
            )

        # Technical check for case B only
        if case.case_name == "DA_FCR_N_MFRR_EAM_FIXEDHYDRO":
            check_mfrr_activation_bound_dual(
                dual_model,
                t=4,
                direction="up",
                epsilon=0.001,
            )

    slack, duals = collect_constraint_results(m, dual_model, da)

    output_dir = RESULTS_DIR / case.case_name

    save_results(summary, operation, inputs, slack, duals, output_dir)
    plot_case_operation(m, batt, case, output_dir, da)
    plot_case_constraints(m, da, case, output_dir)
    print(f"{case.case_name}: {pyo.value(m.Profit):.2f} EUR")



def run_hydro_baseline(da, hydro, inflow):
    """Solve the hydropower baseline and return its schedule in MW."""
    hydro_model = build_hydro_model(
        da_prices=da["price_eur_per_mwh"].tolist(),
        hydro=hydro,
        inflow=inflow,
        delta_h=0.25,
    )

    solve_model(hydro_model)

    # Extract the optimised hydropower schedule [MW]
    hydro_schedule = [
        pyo.value(hydro_model.p_hydro[t])
        for t in hydro_model.T
    ]

    # Save hydropower results
    save_hydro_results(
        hydro_model,
        da,
        inflow,
        RESULTS_DIR / "Hydro_DA",
    )
    return hydro_schedule



def main():
    """Read Excel inputs and run the selected cases."""

    # Read input data
    batt = load_battery_parameters(INPUT_FILE)
    da = load_da_prices(INPUT_FILE)
    cases = load_cases(CASES_FILE)
    hydro = load_hydro_parameters(INPUT_FILE)
    inflow = load_inflow(INPUT_FILE, da, hydro)
    grid = load_grid_parameters(INPUT_FILE)

    hydro_schedule = run_hydro_baseline(da, hydro, inflow)

    # Run the selected battery cases
    for case in cases:
        if case.run_case:
            run_case(case, batt, da, hydro_schedule, grid, hydro, inflow)




if __name__ == "__main__":
    main()
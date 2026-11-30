from pathlib import Path
import pyomo.environ as pyo

from input_data import load_cases, load_battery_parameters, load_da_prices, validate_time_step, load_fcr_prices, load_hydro_parameters, load_inflow, load_grid_parameters, load_mfrr_data
from model import build_model, solve_model, solve_dual_model, build_hydro_model, check_mfrr_activation_bound_dual, check_export_dual
from results import collect_results, collect_constraint_results, save_results, plot_results, save_hydro_results, plot_binding_constraints, plot_results2, plot_binding_constraints2, plot_hydro_comparison, plot_market_conditions, summarise_market_conditions


PROJECT_DIR = Path(__file__).resolve().parent


def run_case(case, batt, da, hydro_schedule, grid, hydro, inflow):
    """Build, solve and save results for one case."""
    validate_time_step(da, case)

    if case.delta_h != 0.25:
        raise ValueError("This version requires 15-minute periods.")

    da_prices = da["price_eur_per_mwh"].tolist()

    fcr_prices, fcr_volumes = load_fcr_prices(
        PROJECT_DIR / "input_data.xlsx",
        da,
        case.include_fcr_n,
    )

    mfrr = load_mfrr_data(
        PROJECT_DIR / "input_data.xlsx", da, case.include_mfrr_eam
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


    if case.case_name in {
        "DA_FCR_N_MFRR_EAM_FIXEDHYDRO",
        "DA_FCR_N_MFRR_EAM_COOPT_HYDRO",
    }:
        check_export_dual(
            dual_model,
            t=53,
            epsilon=0.001,
        )


    # Technical check for Case B only
    if case.case_name == "DA_FCR_N_MFRR_EAM_FIXEDHYDRO":
        check_mfrr_activation_bound_dual(
            dual_model,
            t=4,
            direction="up",
            epsilon=0.001,
        )


    slack, duals = collect_constraint_results(m, dual_model, da)

    output_dir = PROJECT_DIR / "results" / case.case_name

    save_results(summary, operation, inputs, slack, duals, output_dir)
    plot_results2(m, batt, case, output_dir, da)
    plot_binding_constraints2(m, da, case, output_dir)
    print(f"{case.case_name}: {pyo.value(m.Profit):.2f} EUR")


def main():
    """Read Excel inputs and run the selected cases."""

    # Read input data
    batt = load_battery_parameters(PROJECT_DIR / "input_data.xlsx")
    da = load_da_prices(PROJECT_DIR / "input_data.xlsx")
    cases = load_cases(PROJECT_DIR / "cases.xlsx")
    hydro = load_hydro_parameters(PROJECT_DIR / "input_data.xlsx")
    inflow = load_inflow(PROJECT_DIR / "input_data.xlsx", da, hydro)
    grid = load_grid_parameters(PROJECT_DIR / "input_data.xlsx")


    # Read historical market inputs for the overview figure
    fcr_prices, _ = load_fcr_prices(
        PROJECT_DIR / "input_data.xlsx",
        da,
        include_fcr_n=True,
    )

    mfrr = load_mfrr_data(
        PROJECT_DIR / "input_data.xlsx",
        da,
        include_mfrr_eam=True,
    )

    plot_market_conditions(
        da=da,
        fcr_prices=fcr_prices,
        mfrr=mfrr,
        output_dir=PROJECT_DIR / "results" / "Market_conditions",
    )

    market_summary = summarise_market_conditions(
            da=da,
            fcr_prices=fcr_prices,
            mfrr=mfrr,
            mfrr_market_share=0.10,
            minimum_mfrr_bid=1.0,
        )

    output_dir = PROJECT_DIR / "results" / "Market_conditions"
    output_dir.mkdir(parents=True, exist_ok=True)

    market_summary.to_excel(
        output_dir / "market_summary.xlsx",
        index=False,
    )


    # Build and solve the hydropower model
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
        PROJECT_DIR / "results" / "Hydro_DA",
    )

    # Run the selected battery cases
    for case in cases:
        if case.run_case:
            run_case(case, batt, da, hydro_schedule, grid, hydro, inflow)


    plot_hydro_comparison(
        fixed_file=(
            PROJECT_DIR
            / "results"
            / "DA_FCR_N_MFRR_EAM_FIXEDHYDRO"
            / "results.xlsx"
        ),
        coopt_file=(
            PROJECT_DIR
            / "results"
            / "DA_FCR_N_MFRR_EAM_COOPT_HYDRO"
            / "results.xlsx"
        ),
        output_dir=PROJECT_DIR / "results" / "Comparison",
        export_limit=grid.P_export_max,
        import_limit=grid.P_import_max,
    )


if __name__ == "__main__":
    main()
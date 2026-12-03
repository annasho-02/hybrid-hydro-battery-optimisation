from dataclasses import replace
from pathlib import Path

import pandas as pd
import pyomo.environ as pyo

from input_data import (
    load_battery_parameters,
    load_cases,
    load_da_prices,
    load_fcr_prices,
    load_grid_parameters,
    load_hydro_parameters,
    load_inflow,
    load_mfrr_data,
    validate_time_step,
)
from model import build_model
from results import collect_results


PROJECT_DIR = Path(__file__).resolve().parent
INPUT_FILE = PROJECT_DIR / "input_data.xlsx"
CASES_FILE = PROJECT_DIR / "cases.xlsx"
RESULTS_DIR = PROJECT_DIR / "results"

CASE_NAME = "DA_FCR_N_MFRR_EAM_COOPT_HYDRO"
# (attribute, unit in Excel, tested values in that unit)
SWEEPS = (
    ("P_import_max", "MW", (0, 0.5, 1, 2)),
    ("P_export_max", "MW", (12, 13.5, 14, 15.5)),
    ("fcr_market_share", "%", (1, 5, 10, 20)),
    ("mfrr_market_share", "%", (1, 5, 10, 20)),
)
BINDING_TOL_MW = 1e-6


def collect_sensitivity_results(model, da, batt, case):
    summary, dispatch, _ = collect_results(model, da, batt, case)
    report_metrics = [
        "profit_eur", "hydro_da_revenue_eur", "battery_da_revenue_eur",
        "fcr_revenue_eur", "mfrr_revenue_eur", "grid_cost_eur",
        "degradation_cost_eur", "hydro_production_mwh",
        "reservoir_final_million_m3", "spill_total_million_m3",
    ]
    metrics = summary.set_index("metric").loc[report_metrics, "value"].to_dict()
    dt = case.delta_h
    metrics.update({
        "fcr_reserved_mw_h": dispatch["fcr_capacity_mw"].sum() * dt,
        "mfrr_up_mwh": dispatch["mfrr_up_mw"].sum() * dt,
        "mfrr_down_mwh": dispatch["mfrr_down_mw"].sum() * dt,
        "battery_throughput_mwh": (
            dispatch["charge_mw"].sum() + dispatch["discharge_mw"].sum()
        ) * dt,
        "grid_import_mwh": dispatch["grid_import_mw"].sum() * dt,
    })

    dispatch["grid_da_power_mw"] = (
        dispatch["hydro_production_mw"] + dispatch["da_power_mw"]
    )
    dispatch["fcr_grid_margin_mw"] = (
        pyo.value(model.fcr_power_factor) * dispatch["fcr_capacity_mw"]
    )

    grid_constraints = (
        ("grid_import_actual", model.GridImport),
        ("grid_export_actual", model.GridExport),
        ("grid_import_da", model.GridImportBaseline),
        ("grid_export_da", model.GridExportBaseline),
    )
    for label, constraint in grid_constraints:
        binding_column = f"{label}_binding"
        dispatch[binding_column] = [
            abs(constraint[t].slack()) <= BINDING_TOL_MW for t in model.T
        ]
        metrics[f"{binding_column}_quarters"] = int(dispatch[binding_column].sum())

    # The FCR-N reservation and market limit are hourly, repeated in Dispatch.
    fcr = dispatch.iloc[::4]
    capacity = fcr["fcr_capacity_mw"]
    limit = fcr["fcr_market_limit_mw"]
    min_bid = pyo.value(model.fcr_min_bid)
    metrics["fcr_min_bid_eligible_hours"] = int(
        (limit >= min_bid - BINDING_TOL_MW).sum()
    )
    metrics["fcr_volume_cap_binding_active_hours"] = int(
        ((capacity > BINDING_TOL_MW)
         & ((capacity - limit).abs() <= BINDING_TOL_MW)).sum()
    )

    min_bid = pyo.value(model.mfrr_min_bid)
    for direction in ("up", "down"):
        prefix = f"mfrr_{direction}"
        activation = dispatch[f"{prefix}_mw"]
        limit = dispatch[f"{prefix}_limit_mw"]
        market_cap = pyo.value(model.mfrr_market_share) * pd.Series(
            [pyo.value(model.MFRRVolume[t, direction]) for t in model.T],
            index=dispatch.index,
        )
        dispatch[f"{prefix}_market_cap_mw"] = market_cap
        metrics[f"{prefix}_min_bid_eligible_quarters"] = int(
            (limit >= min_bid - BINDING_TOL_MW).sum()
        )
        metrics[f"{prefix}_volume_cap_binding_active_quarters"] = int(
            ((activation > BINDING_TOL_MW)
             & ((activation - market_cap).abs() <= BINDING_TOL_MW)).sum()
        )

    return metrics, dispatch


def main():
    cases = load_cases(CASES_FILE)
    cases_by_name = {case.case_name: case for case in cases}
    case = cases_by_name[CASE_NAME]
    if case.hydro_mode != "cooptimized" or not all((
        case.include_da, case.include_grid_limits, case.include_fcr_n,
        case.include_mfrr_eam
    )):
        raise ValueError("Case C must co-optimise hydro and include DA, grid limits, FCR-N and mFRR.")

    da = load_da_prices(INPUT_FILE)
    validate_time_step(da, case)
    if case.delta_h != 0.25:
        raise ValueError("This version requires 15-minute periods.")

    batt = load_battery_parameters(INPUT_FILE)
    hydro = load_hydro_parameters(INPUT_FILE)
    inflow = load_inflow(INPUT_FILE, da, hydro)
    grid = load_grid_parameters(INPUT_FILE)
    fcr_prices, fcr_volumes = load_fcr_prices(INPUT_FILE, da, case.include_fcr_n)
    mfrr = load_mfrr_data(INPUT_FILE, da, case.include_mfrr_eam)
    da_prices = da["price_eur_per_mwh"].tolist()
    # build_model requires a schedule of this length. Case C optimises hydro internally.
    hydro_schedule = [0.0] * len(da_prices)

    solver = pyo.SolverFactory("appsi_highs")
    # Use a tight gap because some profit differences are small.
    solver.options["mip_rel_gap"] = 1e-7

    dispatch_tables = []

    def run_scenario(run_id, parameter, settings, connection):
        row = {
            "run_id": run_id,
            "parameter": parameter,
            "import_limit_mw": connection.P_import_max,
            "export_limit_mw": connection.P_export_max,
            "fcr_market_share_pct": 100 * settings.fcr_market_share,
            "mfrr_market_share_pct": 100 * settings.mfrr_market_share,
        }
        model = build_model(
            da_prices, batt, settings, fcr_prices, fcr_volumes,
            hydro_schedule, connection, mfrr, hydro, inflow,
        )
        result = solver.solve(model, load_solutions=False)
        termination = result.solver.termination_condition
        row["solver_status"] = str(termination)
        if termination == pyo.TerminationCondition.optimal:
            model.solutions.load_from(result)
            metrics, dispatch = collect_sensitivity_results(model, da, batt, settings)
            row.update(metrics)
            dispatch.insert(0, "run_id", run_id)
            dispatch_tables.append(dispatch)

        print(f"{run_id}: {row['solver_status']}", flush=True)
        return row

    base = run_scenario("base", "base", case, grid)
    if base["solver_status"] != "optimal":
        raise RuntimeError(f"Base case not solved to optimality: {base['solver_status']}")

    base["profit_change_eur"] = 0.0
    summary_rows = [base]
    for field, unit, values in SWEEPS:
        for tested_value in values:
            settings, connection = case, grid
            if unit == "%":
                settings = replace(case, **{field: tested_value / 100})
            else:
                connection = replace(grid, **{field: tested_value})

            if settings == case and connection == grid:
                continue  # The base is already in Summary.

            run_id = f"{field}_{tested_value:g}"
            row = run_scenario(run_id, field, settings, connection)
            if row["solver_status"] == "optimal":
                row["profit_change_eur"] = row["profit_eur"] - base["profit_eur"]
            summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)

    output = RESULTS_DIR / "Sensitivity" / "sensitivity_results.xlsx"
    output.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        tables = {
            "Summary": summary,
            "Dispatch": pd.concat(dispatch_tables, ignore_index=True),
        }
        for name, table in tables.items():
            table.to_excel(writer, sheet_name=name, index=False, freeze_panes=(1, 1))
            writer.sheets[name].auto_filter.ref = writer.sheets[name].dimensions

    print(f"Saved {output}")
    return output


if __name__ == "__main__":
    main()

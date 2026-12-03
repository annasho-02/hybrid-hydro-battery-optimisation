from pathlib import Path

from input_data import load_battery_parameters, load_fcr_prices, load_mfrr_data, load_da_prices, load_grid_parameters
from results import plot_market_participation_comparison, plot_joint_optimisation_comparison, plot_sensitivity, plot_fcr_dispatch_sensitivity, plot_market_conditions, summarise_market_conditions, plot_hydro_comparison


PROJECT_DIR = Path(__file__).resolve().parent
INPUT_FILE = PROJECT_DIR / "input_data.xlsx"
RESULTS_DIR = PROJECT_DIR / "results"
COMPARISON_DIR = RESULTS_DIR / "Comparison"
MARKET_DIR = RESULTS_DIR / "Market_conditions"

case_a_dir = RESULTS_DIR / "DA_FCR_N_BESS_FIXEDHYDRO"
case_b_dir = RESULTS_DIR / "DA_FCR_N_MFRR_EAM_FIXEDHYDRO"
case_c_dir = RESULTS_DIR / "DA_FCR_N_MFRR_EAM_COOPT_HYDRO"

case_a_file = case_a_dir / f"results_{case_a_dir.name}.xlsx"
case_b_file = case_b_dir / f"results_{case_b_dir.name}.xlsx"
case_c_file = case_c_dir / f"results_{case_c_dir.name}.xlsx"

batt = load_battery_parameters(INPUT_FILE)
grid = load_grid_parameters(INPUT_FILE)

# Compare market participation in cases A and B
plot_market_participation_comparison(
    case_a_file=case_a_file,
    case_b_file=case_b_file,
    output_dir=COMPARISON_DIR,
    batt=batt,
)

# Compare fixed and co-optimised hydropower in cases B and C
plot_joint_optimisation_comparison(
    case_b_file=case_b_file,
    case_c_file=case_c_file,
    output_dir=COMPARISON_DIR,
    export_limit_mw=grid.P_export_max,
    import_limit_mw=grid.P_import_max,
    fcr_power_factor=1.34,
)

plot_hydro_comparison(
    fixed_file=case_b_file,
    coopt_file=case_c_file,
    output_dir=COMPARISON_DIR,
    export_limit=grid.P_export_max,
    import_limit=grid.P_import_max,
)

# Sensitivity figures
sensitivity_dir = RESULTS_DIR / "Sensitivity"
plot_sensitivity(sensitivity_dir)
plot_fcr_dispatch_sensitivity(sensitivity_dir)

# Historical market conditions
da = load_da_prices(INPUT_FILE)
fcr_prices, _ = load_fcr_prices(INPUT_FILE, da, include_fcr_n=True)
mfrr = load_mfrr_data(INPUT_FILE, da, include_mfrr_eam=True)

MARKET_DIR.mkdir(parents=True, exist_ok=True)

plot_market_conditions(
    da=da,
    fcr_prices=fcr_prices,
    mfrr=mfrr,
    output_dir=MARKET_DIR,
)

market_summary = summarise_market_conditions(
    da=da,
    fcr_prices=fcr_prices,
    mfrr=mfrr,
    mfrr_market_share=0.10,
    minimum_mfrr_bid=1.0,
)
market_summary.to_excel(MARKET_DIR / "market_summary.xlsx", index=False)
from pathlib import Path

from input_data import load_battery_parameters
from results import plot_market_participation_comparison, plot_joint_optimisation_comparison, plot_sensitivity, plot_fcr_dispatch_sensitivity

PROJECT_DIR = Path(__file__).resolve().parent

batt = load_battery_parameters(
    PROJECT_DIR / "input_data.xlsx"
)

plot_market_participation_comparison(
    case_a_file=(
        PROJECT_DIR / "results"
        / "DA_FCR_N_BESS_FIXEDHYDRO"
        / "results.xlsx"
    ),
    case_b_file=(
        PROJECT_DIR / "results"
        / "DA_FCR_N_MFRR_EAM_FIXEDHYDRO"
        / "results.xlsx"
    ),
    output_dir=PROJECT_DIR / "results" / "Comparison",
    batt=batt,
)

print("Comparison figure saved.")



plot_joint_optimisation_comparison(
    case_b_file=(
        PROJECT_DIR
        / "results"
        / "DA_FCR_N_MFRR_EAM_FIXEDHYDRO"
        / "results.xlsx"
    ),
    case_c_file=(
        PROJECT_DIR
        / "results"
        / "DA_FCR_N_MFRR_EAM_COOPT_HYDRO"
        / "results.xlsx"
    ),
    output_dir=(
        PROJECT_DIR / "results" / "Comparison"
    ),
    export_limit_mw=14.0,
    import_limit_mw=2.0,
    fcr_power_factor=1.34,
)


plot_sensitivity(PROJECT_DIR / "results")

plot_fcr_dispatch_sensitivity(PROJECT_DIR / "results")
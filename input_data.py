from dataclasses import dataclass
from pathlib import Path
import pandas as pd


# Store battery parameters
@dataclass
class BatteryParams:
    # Power limits [MW]
    P_ch_max: float
    P_dis_max: float

    # Energy limits and initial energy [MWh]
    E_min: float
    E_max: float
    e_init: float

    # Efficiencies [-]
    eta_ch: float
    eta_dis: float

    # Costs [EUR/MWh]
    grid_tariff: float        # Assumed to apply only to charging energy drawn from the grid.
    degr_cost_per_mwh: float


# Store the settings for one case
@dataclass
class CaseSettings:
    case_name: str
    run_case: bool
    delta_h: float
    include_da: bool
    include_fcr_n: bool
    include_grid_tariff: bool
    include_degradation: bool
    prevent_simultaneous: bool      #evt droppe ?


def read_bool(value, label):
    """Convert Excel TRUE/FALSE or 1/0 values to Python booleans."""
    text = str(value).strip().lower()

    if text in ("true", "1", "1.0"):
        return True

    if text in ("false", "0", "0.0"):
        return False

    raise ValueError(
        f"{label}: expected TRUE/FALSE or 1/0, got {value!r}"
    )


def load_cases(path):
    """Read case settings from Excel."""
    df = pd.read_excel(
        path,
        sheet_name="Cases",
        usecols="A:H"
    ).dropna(how="all")

    cases = []

    for _, row in df.iterrows():
        case = CaseSettings(
            case_name=str(row["case_name"]).strip(),
            run_case=read_bool(row["run_case"], "run_case"),
            delta_h=float(row["delta_h"]),
            include_da=read_bool(row["include_da"], "include_da"),
            include_fcr_n=read_bool(row["include_fcr_n"], "include_fcr_n"),
            include_grid_tariff=read_bool(row["include_grid_tariff"], "include_grid_tariff"),
            include_degradation=read_bool(row["include_degradation"], "include_degradation"),
            prevent_simultaneous=read_bool(row["prevent_simultaneous"], "prevent_simultaneous"),
        )

        cases.append(case)

    return cases


def load_input_data(path):                                                  #vurdere å dele opp denne funksjonen i to, en for batteri og en for DA
    """Read battery parameters and day-ahead prices from Excel."""

    # Read battery parameters
    df = pd.read_excel(
        path,
        sheet_name="Battery",
        usecols="A:B"
    ).dropna(how="all")

    values = df.set_index("parameter")["value"]

    batt = BatteryParams(
        P_ch_max=float(values["P_ch_max"]),
        P_dis_max=float(values["P_dis_max"]),
        E_min=float(values["E_min"]),
        E_max=float(values["E_max"]),
        e_init=float(values["e_init"]),
        eta_ch=float(values["eta_ch"]),
        eta_dis=float(values["eta_dis"]),
        grid_tariff=float(values["grid_tariff"]),
        degr_cost_per_mwh=float(values["degr_cost_per_mwh"]),
    )

    # Read day-ahead data
    da = pd.read_excel(
        path,
        sheet_name="DA",
        usecols="A:C"
    ).dropna(how="all")

    # Interpret Excel timestamps as local Norwegian time
    for column in ["timestamp_start", "timestamp_end"]:
        da[column] = (
            pd.to_datetime(da[column])
            .dt.tz_localize("Europe/Oslo")
        )

    # Convert prices to numbers
    da["price_eur_per_mwh"] = pd.to_numeric(
        da["price_eur_per_mwh"]
    )

    return batt, da.reset_index(drop=True)


def validate_time_step(da, case):
    """Check that the data intervals match the model time step."""
    durations = (
        da["timestamp_end"] - da["timestamp_start"]
    ).dt.total_seconds() / 3600

    if not all(abs(durations - case.delta_h) < 1e-8):
        raise ValueError(
            f"{case.case_name}: delta_h does not match the DA intervals."
        )


def load_fcr_prices(path, da, include_fcr_n, area="NO3"):
    """Read FCR-N prices for the area and hours used in the model."""
    if len(da) % 4 != 0:
        raise ValueError("DA data must contain complete hours.")

    if not include_fcr_n:
        return [0.0] * (len(da) // 4)

    # Read the source data
    fcr = pd.read_excel(
        path,
        sheet_name="FCR_N",
    ).dropna(how="all")

    # Select bidding zone
    fcr = fcr.loc[
        fcr["Area"].astype(str).str.strip() == area
    ].copy()

    if fcr.empty:
        raise ValueError(f"No FCR-N data found for {area}.")

    # Convert timestamps, including the source UTC offset
    fcr["timestamp_start"] = (
        pd.to_datetime(
            fcr["Time(Local)"],
            format="%d.%m.%Y %H:%M:%S %z",
            utc=True,
            errors="raise",
        )
        .dt.tz_convert("Europe/Oslo")
    )

    # Convert decimal commas to decimal points
    fcr["price_eur_per_mw_h"] = pd.to_numeric(
        fcr["FCR-N Price EUR/MW"]
        .astype(str)
        .str.strip()
        .str.replace(",", ".", regex=False),
        errors="raise",
    )

    # Find the hourly timestamps covered by the DA data
    expected = pd.DatetimeIndex(
        da["timestamp_start"].iloc[::4]
    )

    # Select the matching delivery hours
    selected = fcr.loc[
        fcr["timestamp_start"].isin(expected)
    ].copy()

    if selected["timestamp_start"].duplicated().any():
        raise ValueError(
            f"Duplicate FCR-N delivery hours found for {area}."
        )

    # Arrange prices in the same order as the DA hours
    prices = selected.set_index("timestamp_start")[
        "price_eur_per_mw_h"
    ].reindex(expected)

    if prices.isna().any():
        missing = prices.index[prices.isna()].tolist()
        raise ValueError(
            f"Missing FCR-N prices for {area}: {missing}"
        )

    return prices.tolist()
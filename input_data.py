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
    prevent_simultaneous: bool      
    fcr_market_share: float
    hydro_mode: str
    include_grid_limits: bool
    include_mfrr_eam: bool
    mfrr_market_share: float
    enforce_da_soc: bool


# Store hydro parameters
@dataclass
class HydroParameters:
    P_hydro_max: float       
    V_max: float             
    V_init: float            
    V_end_min: float         
    energy_equivalent: float 
    inflow_scale: float     


# Store grid connection parameters
@dataclass
class GridParameters:
    P_export_max: float  # Maximum export to the grid [MW]
    P_import_max: float  # Maximum import from the grid [MW]
    grid_tariff: float        # Assumed to apply only to charging energy drawn from the grid.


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
        sheet_name="Cases"
    ).dropna(how="all")

    cases = []

    for _, row in df.iterrows():

        hydro_mode = str(row["hydro_mode"]).strip().lower()

        if hydro_mode not in ("none", "fixed", "cooptimized"):
            raise ValueError(
                f"Invalid hydro_mode: {hydro_mode!r}. "
                "Expected 'none', 'fixed' or 'cooptimized'."
            )

        case = CaseSettings(
            case_name=str(row["case_name"]).strip(),
            run_case=read_bool(row["run_case"], "run_case"),
            delta_h=float(row["delta_h"]),
            include_da=read_bool(row["include_da"], "include_da"),
            include_fcr_n=read_bool(row["include_fcr_n"], "include_fcr_n"),
            include_grid_tariff=read_bool(row["include_grid_tariff"], "include_grid_tariff"),
            include_degradation=read_bool(row["include_degradation"], "include_degradation"),
            prevent_simultaneous=read_bool(row["prevent_simultaneous"], "prevent_simultaneous"),
            fcr_market_share=float(row["fcr_market_share"]),
            hydro_mode=hydro_mode,
            include_grid_limits=read_bool(row["include_grid_limits"], "include_grid_limits"),
            include_mfrr_eam=read_bool(row["include_mfrr_eam"], "include_mfrr_eam"),
            mfrr_market_share=float(row["mfrr_market_share"]),
            enforce_da_soc=read_bool(row["enforce_da_soc"], "enforce_da_soc"),
        )

        cases.append(case)

    return cases


def load_battery_parameters(path):
    """Read battery parameters from Excel."""

    df = pd.read_excel(
        path,
        sheet_name="Battery",
        usecols="A:B",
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
        degr_cost_per_mwh=float(values["degr_cost_per_mwh"]),
    )

    return batt


def load_da_prices(path):
    """Read and validate DA prices for the selected day."""

    da = pd.read_excel(
        path,
        sheet_name="DA",
        usecols="A:C",
    ).dropna(how="all")

     # Rename the source columns to the names used in the model
    da = da.rename(columns={
        "Delivery Start (CET)": "timestamp_start",
        "Delivery End (CET)": "timestamp_end",
        "NO3 Price (EUR)": "price_eur_per_mwh",
    })

    # Convert dates and times
    for column in ["timestamp_start", "timestamp_end"]:
        da[column] = pd.to_datetime(
            da[column],
            dayfirst=True,
            errors="raise",
        )

        if da[column].isna().any():
            raise ValueError(f"Missing DA timestamps in {column}.")

    # Select the analysis day
    start = pd.Timestamp("2025-11-19")
    end = start + pd.Timedelta(days=1)

    da = da.loc[
        (da["timestamp_start"] >= start)
        & (da["timestamp_start"] < end)
    ].copy()

    # Interpret timestamps as local Norwegian time
    for column in ["timestamp_start", "timestamp_end"]:
        da[column] = da[column].dt.tz_localize("Europe/Oslo")

    # Convert prices to numbers
    da["price_eur_per_mwh"] = pd.to_numeric(
        da["price_eur_per_mwh"],
        errors="raise",
    )

    if da["price_eur_per_mwh"].isna().any():
        raise ValueError("Missing DA prices for the selected day.")

    # Expected delivery periods for the selected day
    expected_start = pd.date_range(
        start=start.tz_localize("Europe/Oslo"),
        end=end.tz_localize("Europe/Oslo"),
        freq="15min",
        inclusive="left",
    )

    if len(da) != len(expected_start):
        raise ValueError(
            f"Expected {len(expected_start)} DA periods "
            f"for the selected day, found {len(da)}."
        )

    timestamps = pd.DatetimeIndex(da["timestamp_start"])

    if timestamps.has_duplicates:
        raise ValueError("Duplicate DA start times found.")

    if not timestamps.is_monotonic_increasing:
        raise ValueError(
            "DA periods are not in chronological order."
        )

    # Check for missing periods or incorrect start times
    if not timestamps.equals(expected_start):
        raise ValueError(
            "DA start times do not cover the selected day "
            "at consecutive 15-minute intervals."
        )

    # Check period durations, gaps and overlaps
    expected_end = expected_start + pd.Timedelta(minutes=15)
    actual_end = pd.DatetimeIndex(da["timestamp_end"])

    if not actual_end.equals(expected_end):
        raise ValueError(
            "DA end times do not match the expected "
            "15-minute delivery periods."
        )

    return da.reset_index(drop=True)



def load_hydro_parameters(path):
    """Read hydropower parameters from Excel."""

    df = pd.read_excel(
        path,
        sheet_name="Hydro",
        usecols="A:B"
    ).dropna(how="all")

    values = df.set_index("parameter")["value"]

    hydro = HydroParameters(
        P_hydro_max=float(values["P_hydro_max"]),
        V_max=float(values["V_max"]),
        V_init=float(values["V_init"]),
        V_end_min=float(values["V_end_min"]),
        energy_equivalent=float(values["energy_equivalent"]),
        inflow_scale=float(values["inflow_scale"]),
    )

    return hydro


def load_inflow(path, da, hydro):
    """Read daily inflow and match it to the DA periods."""

    # Read the original Krinsvatn data
    inflow = pd.read_excel(
        path,
        sheet_name="Inflow",
        usecols="A:B",
    ).dropna(how="all")

    # Use the date, without the time of day
    inflow["date"] = pd.to_datetime(
        inflow["date"],
        errors="raise",
    ).dt.date

    inflow["inflow_m3s"] = pd.to_numeric(
        inflow["inflow_m3s"],
        errors="raise",
    )

    if inflow["date"].duplicated().any():
        raise ValueError("Duplicate dates found in the inflow data.")

    # Find the inflow for each DA period
    daily_inflow = inflow.set_index("date")["inflow_m3s"]
    da_dates = da["timestamp_start"].dt.date
    matched_inflow = da_dates.map(daily_inflow)

    if matched_inflow.isna().any():
        missing_dates = da_dates[matched_inflow.isna()].unique()
        raise ValueError(f"Missing inflow data for: {missing_dates}")

    # Scale the inflow to the modelled hydropower plant
    scaled_inflow = matched_inflow * hydro.inflow_scale

    return scaled_inflow.tolist()


def load_grid_parameters(path):
    """Read shared grid connection limits from Excel."""

    df = pd.read_excel(
        path,
        sheet_name="Grid",
        usecols="A:B",
    ).dropna(how="all")

    values = df.set_index("parameter")["value"]

    grid = GridParameters(
        P_export_max=float(values["P_export_max"]),
        P_import_max=float(values["P_import_max"]),
        grid_tariff=float(values["grid_tariff"]),
    )

    if grid.P_export_max < 0 or grid.P_import_max < 0:
        raise ValueError("Grid capacities must be non-negative.")

    return grid



def load_mfrr_data(path, da, include_mfrr_eam):
    if not include_mfrr_eam:
        return {
            name: [0.0] * len(da)
            for name in ("price_up", "price_down", "sa_up", "sa_down")
        }

    expected = pd.DatetimeIndex(da["timestamp_start"])
    data = {}

    for sheet, columns, names in (
        ("mFRR Prices", "A:D", ["day", "period", "price_up", "price_down"]),
        ("mFRR Energy Bids", "A:C,G", ["day", "period", "sa_up", "sa_down"]),
    ):
        df = pd.read_excel(
            path, sheet_name=sheet, skiprows=2, header=None,
            usecols=columns, names=names,
        ).dropna(how="all")

        start = df["period"].str.split(" - ", n=1).str[0].str.strip()
        df["timestamp_start"] = pd.to_datetime(
            df["day"].astype(str).str.strip() + " " + start,
            format="%d.%m.%Y %H:%M",
        ).dt.tz_localize("Europe/Oslo")

        aligned = df.set_index("timestamp_start", verify_integrity=True)
        aligned = aligned.reindex(expected)

        for name in names[2:]:
            values = pd.to_numeric(aligned[name], errors="raise")
            if values.isna().any():
                raise ValueError(f"Missing {name} data for one or more DA periods.")
            if name.startswith("sa_") and (values < 0).any():
                raise ValueError(f"{name} cannot contain negative volumes.")
            data[name] = values.tolist()

    return data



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
        hours = len(da) // 4
        return [0.0] * hours, [0.0] * hours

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

    # Read the FCR-N volume for the selected hours
    selected["volume_mw"] = pd.to_numeric(
        selected["FCR-N Volume MW"]
        .astype(str)
        .str.strip()
        .str.replace(",", ".", regex=False),
        errors="raise",
    )

    volumes = selected.set_index("timestamp_start")[
        "volume_mw"
    ].reindex(expected)

    if volumes.isna().any():
        missing = volumes.index[volumes.isna()].tolist()
        raise ValueError(
            f"Missing FCR-N volumes for {area}: {missing}"
        )

    if (volumes < 0).any():
        raise ValueError("FCR-N volumes cannot be negative.")

    return prices.tolist(), volumes.tolist()
from dataclasses import asdict

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pyomo.environ as pyo

from pathlib import Path

import numpy as np
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D


def collect_results(m, da, batt, case):
    """Collect model results in tables."""
    rows = []

    for t in m.T:
        rows.append({
            "timestamp_start": da.iloc[t]["timestamp_start"].strftime("%d.%m.%Y %H:%M"),
            "timestamp_end": da.iloc[t]["timestamp_end"].strftime("%d.%m.%Y %H:%M"),
            "da_price_eur_per_mwh": pyo.value(m.lambda_DA[t]),
            "charge_mw": pyo.value(m.p_ch[t]),
            "discharge_mw": pyo.value(m.p_dis[t]),
            "da_power_mw": pyo.value(m.p_DA[t]),
            "battery_actual_power_mw": pyo.value(m.p_battery_actual[t]),
            "mfrr_up_mw": pyo.value(m.p_MFRR[t, "up"]),
            "mfrr_down_mw": pyo.value(m.p_MFRR[t, "down"]),
            "mfrr_up_limit_mw": pyo.value(m.MFRRLimit[t, "up"]),
            "mfrr_down_limit_mw": pyo.value(m.MFRRLimit[t, "down"]),
            "hydro_production_mw": pyo.value(m.p_hydro[t]),
            "grid_power_mw": pyo.value(m.p_grid[t]),
            "energy_start_mwh": pyo.value(m.e[t]),
            "energy_end_mwh": pyo.value(m.e[t + 1]),
            "fcr_capacity_mw": pyo.value(m.r_FCR[t // 4]),
            "fcr_price_eur_per_mw_h": pyo.value(m.lambda_FCR[t // 4]),
            "fcr_market_volume_mw": pyo.value(m.FCRVolume[t // 4]),
            "fcr_market_limit_mw": pyo.value(m.fcr_market_share * m.FCRVolume[t // 4]),
            "grid_import_mw": max(0.0, -pyo.value(m.p_grid[t])),
        })

        if case.hydro_mode in ("fixed", "cooptimized"):
            rows[-1]["reservoir_start_million_m3"] = pyo.value(
                m.v[t]
            )
            rows[-1]["reservoir_end_million_m3"] = pyo.value(
                m.v[t + 1]
            )
            rows[-1]["spill_m3s"] = pyo.value(
                m.spill[t]
            )
            rows[-1]["spill_volume_million_m3"] = (
                pyo.value(m.spill[t])
                * 3600
                * case.delta_h
                / 1_000_000
            )

        if case.enforce_da_soc:
            rows[-1]["da_energy_start_mwh"] = pyo.value(m.e_DA[t])
            rows[-1]["da_energy_end_mwh"] = pyo.value(m.e_DA[t + 1])

    operation = pd.DataFrame(rows)

    summary = pd.DataFrame({
        "metric": [
            "case_name",
            "battery_da_revenue_eur",
            "hydro_da_revenue_eur",
            "total_da_revenue_eur",
            "fcr_revenue_eur",
            "mfrr_revenue_eur",
            "grid_cost_eur",
            "degradation_cost_eur",
            "battery_profit_eur",
            "profit_eur",
        ],
        "value": [
            case.case_name,
            pyo.value(m.DARevenue),
            pyo.value(m.HydroDARevenue),
            pyo.value(m.TotalDARevenue),
            pyo.value(m.FCRRevenue),
            pyo.value(m.MFRRRevenue),
            pyo.value(m.GridCost),
            pyo.value(m.DegradationCost),
            pyo.value(m.BatteryProfit),
            pyo.value(m.Profit),
        ],
    })

    if case.hydro_mode in ("fixed", "cooptimized"):
        T = len(m.T)

        hydro_summary = pd.DataFrame(
            [
                (
                    "hydro_production_mwh",
                    sum(
                        pyo.value(m.p_hydro[t]) * case.delta_h
                        for t in m.T
                    ),
                ),
                (
                    "reservoir_initial_million_m3",
                    pyo.value(m.v[0]),
                ),
                (
                    "reservoir_final_million_m3",
                    pyo.value(m.v[T]),
                ),
                (
                    "reservoir_change_million_m3",
                    pyo.value(m.v[T]) - pyo.value(m.v[0]),
                ),
                (
                    "spill_total_million_m3",
                    sum(
                        pyo.value(m.spill[t])
                        * 3600
                        * case.delta_h
                        / 1_000_000
                        for t in m.T
                    ),
                ),
            ],
            columns=["metric", "value"],
        )

        summary = pd.concat(
            [summary, hydro_summary],
            ignore_index=True,
        )

    inputs = pd.DataFrame(
        list(asdict(batt).items()) + list(asdict(case).items()),
        columns=["parameter", "value"],
    )

    return summary, operation, inputs



def collect_constraint_results(m, dual_model, da):
    """Collect slack and dual values for each constraint and time."""

    period_constraints = {
        "PowerLink", "SOC",
        "ChargingLimit", "DischargingLimit",
        "NoSimCh", "NoSimDis",
        "FCRUpPower", "FCRDownPower",
        "GridExport", "GridImport",
        "FCRUpPowerActual", "FCRDownPowerActual",
        "GridExportBaseline", "GridImportBaseline",
        "MFRROneDirection",
        "DAPowerLink", "DANoSimCh", "DANoSimDis", "DASOC",
        "ReservoirBalance", "HourlyHydro",
        "GridImportDefinition",
    }

    hourly_constraints = {
        "FCRMinimumBid", "FCRParticipation",
        "FCRMarketVolume",
    }

    energy_constraints = {
        "FCRUpEnergy", "FCRDownEnergy",
        "FCRUpEnergyDA", "FCRDownEnergyDA",
    }

    # Create one row for each period start, plus the final energy point
    times = da["timestamp_start"].tolist()
    times.append(da.iloc[-1]["timestamp_end"])

    slack_rows = []
    dual_rows = []

    for con in m.component_data_objects(
        pyo.Constraint, active=True
    ):
        name = con.parent_component().local_name
        index = con.index()

        # Find the correct row and column name
        if name in period_constraints:
            time_index = index
            column = name

        elif name in {"MFRRMinimumBid", "MFRRParticipation"}:
            time_index, direction = index
            column = f"{name}_{direction}"

        elif name in hourly_constraints:
            time_index = index * 4
            column = name

        elif name in energy_constraints:
            time_index, offset = index
            label = "start" if offset == 0 else "end"
            column = f"{name}_{label}"

        elif name == "EnergyLimits":
            time_index = index
            column = name

        elif name in {"InitSOC", "InitReservoir"}:
            time_index = 0
            column = name

        elif name in {"TerminalSOC", "TerminalReservoir"}:
            time_index = len(da)
            column = name

        else:
            raise ValueError(
                f"Timestamp mapping missing for constraint: {name}"
            )

        timestamp = times[time_index].strftime(
            "%d.%m.%Y %H:%M %z"
        )

        # Calculate slack from the original solution
        body = pyo.value(con.body)

        if con.has_lb():
            slack_rows.append({
                "timestamp": timestamp,
                "constraint": f"{column}_lower",
                "slack": body - pyo.value(con.lower),
            })

        if con.has_ub():
            slack_rows.append({
                "timestamp": timestamp,
                "constraint": f"{column}_upper",
                "slack": pyo.value(con.upper) - body,
            })

        # Retrieve dual from the fixed-integer LP copy
        lp_con = dual_model.find_component(con.name)

        if lp_con is None:
            raise ValueError(
                f"Constraint missing in dual model: {con.name}"
            )

        dual_rows.append({
            "timestamp": timestamp,
            "constraint": column,
            "dual": dual_model.dual.get(lp_con, None),
        })

    # Convert from one row per constraint to one column per constraint
    slack = pd.DataFrame(slack_rows).pivot(
        index="timestamp",
        columns="constraint",
        values="slack",
    )

    duals = pd.DataFrame(dual_rows).pivot(
        index="timestamp",
        columns="constraint",
        values="dual",
    )

    # Keep the same chronological order as the input data
    time_labels = [
        time.strftime("%d.%m.%Y %H:%M %z")
        for time in times
    ]

    slack = slack.reindex(time_labels).reset_index()
    duals = duals.reindex(time_labels).reset_index()

    slack.columns.name = None
    duals.columns.name = None

    return slack, duals



# Replace results.xlsx when rerunning a case with the same name.
def save_results(
    summary, operation, inputs, slack, duals, output_dir
):
    """Save results, slack and dual values to Excel."""
    output_dir.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(output_dir / "results.xlsx") as writer:
        summary.to_excel(
            writer, sheet_name="Summary", index=False
        )
        operation.to_excel(
            writer, sheet_name="Operation", index=False
        )
        inputs.to_excel(
            writer, sheet_name="Inputs", index=False
        )
        slack.to_excel(
            writer, sheet_name="Slack", index=False
        )
        duals.to_excel(
            writer, sheet_name="Duals", index=False
        )


def save_hydro_results(m, da, inflow, output_dir):
    """Save the hydropower schedule and reservoir results to Excel."""

    rows = []

    for t in m.T:
        rows.append({
            "timestamp_start": da.iloc[t]["timestamp_start"].strftime(
                "%Y-%m-%d %H:%M:%S %z"
            ),
            "timestamp_end": da.iloc[t]["timestamp_end"].strftime(
                "%Y-%m-%d %H:%M:%S %z"
            ),
            "da_price_eur_per_mwh": da.iloc[t]["price_eur_per_mwh"],
            "hydro_production_mw": pyo.value(m.p_hydro[t]),
            "inflow_m3s": inflow[t],
            "spill_m3s": pyo.value(m.spill[t]),
            "reservoir_start_mill_m3": pyo.value(m.v[t]),
            "reservoir_end_mill_m3": pyo.value(m.v[t + 1]),
        })

    operation = pd.DataFrame(rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    operation.to_excel(output_dir / "hydro_results.xlsx", index=False)



def plot_results(m, batt, case, output_dir, da):
    """Plot prices, battery operation and FCR-N reserves."""
    hours = [t * case.delta_h for t in range(len(m.T) + 1)]

    da_prices = [pyo.value(m.lambda_DA[t]) for t in m.T]
    charging = [-pyo.value(m.p_ch[t]) for t in m.T]
    discharging = [pyo.value(m.p_dis[t]) for t in m.T]
    energy = [pyo.value(m.e[k]) for k in m.E]

    # Repeat hourly FCR-N values for the four DA periods
    reserve = [pyo.value(m.r_FCR[t // 4]) for t in m.T]
    fcr_prices = [pyo.value(m.lambda_FCR[t // 4]) for t in m.T]
    fcr_market_limit = [pyo.value(m.fcr_market_share * m.FCRVolume[t // 4]) for t in m.T]       # Maximum FCR-N offer based on the assumed market share

    power_factor = pyo.value(m.fcr_power_factor)
    duration = pyo.value(m.fcr_energy_hours)

    # Available DA power after reserving FCR-N capacity
    upper_power = [
        batt.P_dis_max - power_factor * r for r in reserve
    ]
    lower_power = [
        -batt.P_ch_max + power_factor * r for r in reserve
    ]

    # Allowed stored-energy range with FCR-N
    lower_energy = [
        batt.E_min + r * duration / batt.eta_dis for r in reserve
    ]
    upper_energy = [
        batt.E_max - batt.eta_ch * r * duration for r in reserve
    ]

    fig, axes = plt.subplots(
        5, 1,
        figsize=(13, 14),
        sharex=True,
        constrained_layout=True,
    )

    # 1. Day-ahead prices
    axes[0].stairs(da_prices, hours, color="black")
    axes[0].set_ylabel("DA price\n[EUR/MWh]")

    # 2. DA charging and discharging
    axes[1].stairs(
        charging, hours,
        color="tab:blue",
        fill=True, alpha=0.7, label="Battery charging",
    )
    axes[1].stairs(
        discharging, hours,
        color="tab:orange",
        fill=True, alpha=0.7, label="Battery discharging",
    )
    axes[1].stairs(
        upper_power, hours,
        color="grey", linestyle="--", label="Battery power bounds with FCR-N\n(excludes energy and grid constraints)",
    )
    axes[1].stairs(
        lower_power, hours,
        color="grey", linestyle="--",
    )
    axes[1].axhline(0, color="black", linewidth=0.7)
    axes[1].set_ylabel("Power [MW]")
    axes[1].legend(loc="upper right")

    # 3. FCR-N capacity and price
    axes[2].stairs(
        reserve, hours,
        color="tab:purple", label="FCR-N capacity",
    )
    axes[2].set_ylim(0, 1.1 * max(max(reserve), 0.1))
    axes[2].set_ylabel("FCR-N capacity\n[MW]", color="tab:purple")

    if case.include_fcr_n:
        price_axis = axes[2].twinx()
        price_axis.stairs(
            fcr_prices, hours,
            color="tab:brown", linestyle="--", label="FCR-N price",
        )
        price_axis.set_ylabel(
            "FCR-N price\n[EUR/(MW h)]", color="tab:brown",
        )

        # Combine labels from both axes
        lines, labels = axes[2].get_legend_handles_labels()
        price_lines, price_labels = price_axis.get_legend_handles_labels()
        axes[2].legend(
            lines + price_lines,
            labels + price_labels,
            loc="upper right",
        )
    else:
        axes[2].legend(loc="upper right")

    # 4. Stored energy and allowed range
    if case.include_fcr_n:
        # Extend the final value to match the time edges
        axes[3].fill_between(
            hours,
            lower_energy + [lower_energy[-1]],
            upper_energy + [upper_energy[-1]],
            step="post",
            color="tab:grey", alpha=0.12,
            label="Allowed energy range with FCR-N",
        )
        axes[3].stairs(
            lower_energy, hours,
            color="tab:grey", linestyle="--", linewidth=1,
        )
        axes[3].stairs(
            upper_energy, hours,
            color="tab:grey", linestyle="--", linewidth=1,
        )

    axes[3].plot(
        hours, energy,
        color="tab:green", linewidth=1.5,
        label="Stored energy",
    )
    axes[3].axhline(
        batt.E_min,
        color="grey", linestyle=":", label="Battery energy limits",
    )
    axes[3].axhline(
        batt.E_max,
        color="grey", linestyle=":",
    )
    axes[3].set_ylabel("Stored energy\n[MWh]")
    axes[3].set_xticks(range(0, 25, 2))
    axes[3].legend(loc="upper right")

    # 5. Hydropower and shared grid connection
    hydro_power = [
        pyo.value(m.p_hydro[t]) for t in m.T
    ]
    grid_power = [
        pyo.value(m.p_grid[t]) for t in m.T
    ]

    reserve_margin = [power_factor * r for r in reserve]
    grid_upper = [
        p + margin for p, margin in zip(grid_power, reserve_margin)
    ]
    grid_lower = [
        p - margin for p, margin in zip(grid_power, reserve_margin)
    ]

    # Light shading for the reserved response around scheduled power
    if case.include_fcr_n:
        axes[4].fill_between(
            hours,
            grid_lower + [grid_lower[-1]],
            grid_upper + [grid_upper[-1]],
            step="post",
            color="tab:purple",
            alpha=0.12,
            linewidth=0,
            label="Reserved FCR-N margin",
            zorder=1,
        )

    axes[4].stairs(
        grid_power,
        hours,
        color="black",
        linewidth=1.2,
        label="Grid power",
        zorder=3,
    )

    # Draw hydropower above the shading and grid-power curve
    axes[4].stairs(
        hydro_power,
        hours,
        color="tab:blue",
        linestyle="--",
        linewidth=2,
        label="Hydropower production",
        zorder=4,
    )

    if case.include_grid_limits:
        axes[4].axhline(
            pyo.value(m.P_export_max),
            color="tab:red",
            linestyle=":",
            linewidth=1.5,
            label="Grid limits",
            zorder=2,
        )
        axes[4].axhline(
            -pyo.value(m.P_import_max),
            color="tab:red",
            linestyle=":",
            linewidth=1.5,
            zorder=2,
        )

    axes[4].axhline(0, color="grey", linewidth=0.7)
    axes[4].set_ylabel("Grid power\n[MW]")
    axes[4].set_xlabel("Time [h]")
    axes[4].set_xticks(range(0, 25, 2))
    
    
    panel_titles = [
        "(a) DA price",
        "(b) Battery schedule",
        "(c) FCR-N capacity and price",
        "(d) Battery stored energy",
        "(e) Shared grid connection",
    ]

    for ax, title in zip(axes, panel_titles):
        ax.set_title(title, loc="left", fontsize=10)

    # Place legends to the right, outside the data area
    for i in [1, 3, 4]:
        axes[i].legend(
            loc="upper left",
            bbox_to_anchor=(1.02, 1),
            fontsize=8,
            frameon=False,
        )

    # Include both capacity and price in the FCR-N legend
    handles, labels = axes[2].get_legend_handles_labels()

    if case.include_fcr_n:
        price_handles, price_labels = price_axis.get_legend_handles_labels()
        handles += price_handles
        labels += price_labels

    axes[2].legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(1.12, 1),
        fontsize=8,
        frameon=False,
    )
    
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.set_xlim(0, hours[-1])

    # Read the delivery date from the DA input
    delivery_date = da["timestamp_start"].iloc[0].strftime("%d %B %Y")

    grid_label = (
        "with shared grid limits"
        if case.include_grid_limits
        else "without shared grid limits"
    )

    fig.suptitle(
        f"{case.case_name}\n"
        f"{delivery_date} — {grid_label}\n"
        f"Battery DA: {pyo.value(m.DARevenue):.3f} EUR | "
        f"FCR-N: {pyo.value(m.FCRRevenue):.3f} EUR | "
        f"Hydro DA: {pyo.value(m.HydroDARevenue):.3f} EUR\n"
        f"Battery profit: {pyo.value(m.BatteryProfit):.3f} EUR | "
        f"Total profit: {pyo.value(m.Profit):.3f} EUR"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "operation.png", dpi=300)
    fig.savefig(output_dir / "operation.pdf")

    #plt.show()
    plt.close(fig)



def plot_binding_constraints(m, da, case, output_dir, tol=1e-6):
    """Show binding constraints for each DA period."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    if not case.include_fcr_n:
        return

    periods = list(m.T)
    rows = []
    labels = []

    def add_row(label, slack_values):
        # 0: available capacity, 1: binding, 2: violation
        states = [
            2 if s < -tol else 1 if abs(s) <= tol else 0
            for s in slack_values
        ]
        labels.append(label)
        rows.append(states)

    # Shared grid constraints
    if case.include_grid_limits:
        add_row(
            "Grid export",
            [m.GridExport[t].uslack() for t in periods],
        )
        add_row(
            "Grid import",
            [m.GridImport[t].lslack() for t in periods],
        )

    # Battery power reserved for FCR-N
    add_row(
        "Battery upward power",
        [m.FCRUpPower[t].uslack() for t in periods],
    )
    add_row(
        "Battery downward power",
        [m.FCRDownPower[t].uslack() for t in periods],
    )

    # Check both start and end of every period
    add_row(
        "Upward energy buffer",
        [
            min(m.FCRUpEnergy[t, k].uslack() for k in [0, 1])
            for t in periods
        ],
    )
    add_row(
        "Downward energy buffer",
        [
            min(m.FCRDownEnergy[t, k].uslack() for k in [0, 1])
            for t in periods
        ],
    )

    # Repeat the hourly market constraint across its four periods
    add_row(
        "FCR-N market-share limit",
        [m.FCRMarketVolume[t // 4].uslack() for t in periods],
    )

    horizon_hours = len(periods) * case.delta_h

    fig, ax = plt.subplots(
        figsize=(12, 4.5),
        constrained_layout=True,
    )

    # Positive slack, binding, violation
    colours = ["#FFF5FA", "#A779B5", "#C13564"]

    ax.imshow(
        rows,
        aspect="auto",
        interpolation="nearest",
        cmap=ListedColormap(colours),
        vmin=-0.5,
        vmax=2.5,
        extent=(0, horizon_hours, len(rows) - 0.5, -0.5),
    )

    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)

    # Show every hour on the time axis
    ax.set_xticks(range(0, int(horizon_hours) + 1))
    ax.tick_params(axis="x", labelsize=9)

    # Draw the grid above the coloured cells
    ax.set_axisbelow(False)

    # Clear boundaries between constraint rows
    for boundary in range(len(rows) + 1):
        ax.axhline(
            boundary - 0.5,
            color="#aaaaaa",
            linewidth=0.7,
            zorder=3,
        )

    # Clear vertical lines at each full hour
    for hour in range(int(horizon_hours) + 1):
        ax.axvline(
            hour,
            color="#B8A5B5",
            linewidth=0.7,
            zorder=3,
        )

    # Faint lines between the 15-minute periods
    for t in range(1, len(periods)):
        if t % 4 != 0:
            ax.axvline(
                t * case.delta_h,
                color="#EADDE7",
                linewidth=0.3,
                zorder=3,
            )

    ax.set_xlabel("Time [h]")

    delivery_date = da["timestamp_start"].iloc[0].strftime("%d %B %Y")
    ax.set_title(
        f"Binding constraints — {delivery_date}\n"
        "Energy-buffer rows: binding at period start or end"
    )

    ax.legend(
        handles=[
            Patch(facecolor=colours[0], label="Positive slack"),
            Patch(facecolor=colours[1], label="Binding"),
            Patch(facecolor=colours[2], label="Violation"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        frameon=False,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "binding_constraints.png", dpi=300)
    fig.savefig(output_dir / "binding_constraints.pdf")

    #plt.show()
    plt.close(fig)



def plot_results2(m, batt, case, output_dir, da):
    """Plot battery operation, market participation and stored energy."""

    hours = [
        t * case.delta_h
        for t in range(len(m.T) + 1)
    ]

    da_prices = [pyo.value(m.lambda_DA[t]) for t in m.T]
    charging = [-pyo.value(m.p_ch[t]) for t in m.T]
    discharging = [pyo.value(m.p_dis[t]) for t in m.T]
    energy = [pyo.value(m.e[k]) for k in m.E]

    reserve = [
        pyo.value(m.r_FCR[t // 4]) for t in m.T
    ]
    fcr_prices = [
        pyo.value(m.lambda_FCR[t // 4]) for t in m.T
    ]

    hydro_power = [
        pyo.value(m.p_hydro[t]) for t in m.T
    ]
    grid_power = [
        pyo.value(m.p_grid[t]) for t in m.T
    ]

    power_factor = pyo.value(m.fcr_power_factor)
    duration = pyo.value(m.fcr_energy_hours)

    # Power and energy available after reserving FCR-N capacity
    reserve_margin = [
        power_factor * r for r in reserve
    ]

    upper_power = [
        batt.P_dis_max - margin
        for margin in reserve_margin
    ]
    lower_power = [
        -batt.P_ch_max + margin
        for margin in reserve_margin
    ]

    lower_energy = [
        batt.E_min + r * duration / batt.eta_dis
        for r in reserve
    ]
    upper_energy = [
        batt.E_max - batt.eta_ch * r * duration
        for r in reserve
    ]

    panel_count = 6 if case.include_mfrr_eam else 5

    fig, axes = plt.subplots(
        panel_count, 1,
        figsize=(13, 2.5 * panel_count),
        sharex=True,
        constrained_layout=True,
    )

    da_ax = axes[0]
    battery_ax = axes[1]

    if case.include_mfrr_eam:
        mfrr_ax = axes[2]
        fcr_ax = axes[3]
        energy_ax = axes[4]
        grid_ax = axes[5]
    else:
        fcr_ax = axes[2]
        energy_ax = axes[3]
        grid_ax = axes[4]

    price_axes = {}

    # 1. DA price
    da_ax.stairs(
        da_prices, hours,
        color="black",
        linewidth=1.2,
    )
    da_ax.set_ylabel("DA price\n[EUR/MWh]")

    # 2. Battery charging and discharging
    battery_ax.stairs(
        charging, hours,
        color="tab:blue",
        fill=True,
        alpha=0.7,
        label="Battery charging",
    )
    battery_ax.stairs(
        discharging, hours,
        color="tab:orange",
        fill=True,
        alpha=0.7,
        label="Battery discharging",
    )

    if case.include_fcr_n:
        battery_ax.stairs(
            upper_power, hours,
            color="grey",
            linestyle="--",
            linewidth=1,
            label="Power bounds with FCR-N\n"
                  "(excludes energy and grid limits)",
        )
        battery_ax.stairs(
            lower_power, hours,
            color="grey",
            linestyle="--",
            linewidth=1,
        )

    battery_ax.axhline(
        0, color="grey", linewidth=0.7
    )
    battery_ax.set_ylabel("Battery power\n[MW]")

    # 3. mFRR activation and prices in activated periods
    if case.include_mfrr_eam:
        mfrr_up = [
            pyo.value(m.p_MFRR[t, "up"])
            for t in m.T
        ]
        mfrr_down = [
            pyo.value(m.p_MFRR[t, "down"])
            for t in m.T
        ]

        mfrr_ax.stairs(
            mfrr_up, hours,
            color="tab:orange",
            fill=True,
            alpha=0.7,
            label="Upward activation",
        )
        mfrr_ax.stairs(
            [-p for p in mfrr_down], hours,
            color="tab:blue",
            fill=True,
            alpha=0.7,
            label="Downward activation",
        )

        mfrr_ax.axhline(
            0, color="grey", linewidth=0.7
        )
        mfrr_ax.set_ylabel("mFRR activation\n[MW]")

        mfrr_price_ax = mfrr_ax.twinx()

        # Place prices at the centre of each activated quarter-hour
        for direction, volumes, colour, marker in (
            ("up", mfrr_up, "tab:orange", "^"),
            ("down", mfrr_down, "tab:blue", "v"),
        ):
            active_periods = [
                t for t in m.T
                if volumes[t] > 1e-6
            ]

            if active_periods:
                mfrr_price_ax.scatter(
                    [
                        hours[t] + case.delta_h / 2
                        for t in active_periods
                    ],
                    [
                        pyo.value(m.lambda_MFRR[t, direction])
                        for t in active_periods
                    ],
                    color=colour,
                    edgecolors="black",
                    linewidths=0.5,
                    marker=marker,
                    s=45,
                    zorder=5,
                    label=f"mFRR {direction} price when activated",
                )

        mfrr_price_ax.set_ylabel(
            "mFRR price\n[EUR/MWh]"
        )
        price_axes[mfrr_ax] = mfrr_price_ax

    # 4. FCR-N capacity and price
    fcr_ax.stairs(
        reserve, hours,
        color="tab:purple",
        linewidth=1.3,
        label="FCR-N capacity",
    )
    fcr_ax.set_ylim(
        0, 1.15 * max(max(reserve), 0.1)
    )
    fcr_ax.set_ylabel(
        "FCR-N capacity\n[MW]",
        color="tab:purple",
    )

    if case.include_fcr_n:
        fcr_price_ax = fcr_ax.twinx()

        fcr_price_ax.stairs(
            fcr_prices, hours,
            color="tab:brown",
            linestyle="--",
            linewidth=1,
            label="FCR-N price",
        )
        fcr_price_ax.set_ylabel(
            "FCR-N price\n[EUR/(MW h)]",
            color="tab:brown",
        )

        price_axes[fcr_ax] = fcr_price_ax

    # 5. Stored energy and FCR-N energy limits
    if case.include_fcr_n:
        energy_ax.fill_between(
            hours,
            lower_energy + [lower_energy[-1]],
            upper_energy + [upper_energy[-1]],
            step="post",
            color="grey",
            alpha=0.12,
            label="Allowed energy range with FCR-N",
        )
        energy_ax.stairs(
            lower_energy, hours,
            color="grey",
            linestyle="--",
            linewidth=1,
        )
        energy_ax.stairs(
            upper_energy, hours,
            color="grey",
            linestyle="--",
            linewidth=1,
        )

    energy_ax.plot(
        hours, energy,
        color="tab:green",
        linewidth=1.5,
        label="Stored energy",
    )
    energy_ax.axhline(
        batt.E_min,
        color="grey",
        linestyle=":",
        label="Battery energy limits",
    )
    energy_ax.axhline(
        batt.E_max,
        color="grey",
        linestyle=":",
    )
    energy_ax.set_ylabel("Stored energy\n[MWh]")

    # 6. Shared grid connection
    if case.include_fcr_n:
        grid_lower = [
            p - margin
            for p, margin in zip(grid_power, reserve_margin)
        ]
        grid_upper = [
            p + margin
            for p, margin in zip(grid_power, reserve_margin)
        ]

        grid_ax.fill_between(
            hours,
            grid_lower + [grid_lower[-1]],
            grid_upper + [grid_upper[-1]],
            step="post",
            color="tab:purple",
            alpha=0.12,
            label="Reserved FCR-N margin",
        )

    grid_ax.stairs(
        grid_power, hours,
        color="black",
        linewidth=1.2,
        label="Grid power",
    )

    if case.hydro_mode != "none":
        grid_ax.stairs(
            hydro_power, hours,
            color="tab:blue",
            linestyle="--",
            linewidth=1.5,
            label="Hydropower production",
        )

    if case.include_grid_limits:
        grid_ax.axhline(
            pyo.value(m.P_export_max),
            color="tab:red",
            linestyle=":",
            linewidth=1.5,
            label="Grid limits",
        )
        grid_ax.axhline(
            -pyo.value(m.P_import_max),
            color="tab:red",
            linestyle=":",
            linewidth=1.5,
        )

    grid_ax.axhline(
        0, color="grey", linewidth=0.7
    )
    grid_ax.set_ylabel("Grid power\n[MW]")

    if case.include_grid_limits:
        lower_limit = -pyo.value(m.P_import_max)
        upper_limit = pyo.value(m.P_export_max)

        ticks = [
            tick for tick in grid_ax.get_yticks()
            if lower_limit < tick < upper_limit
        ]
        grid_ax.set_yticks([lower_limit] + ticks + [upper_limit])
        grid_ax.set_ylim(lower_limit - 0.5, upper_limit + 0.5)

    grid_ax.set_xlabel("Time from start [h]")

    # Titles and legends
    panel_titles = [
        "DA price",
        "Battery schedule",
    ]

    if case.include_mfrr_eam:
        panel_titles.append("mFRR activation and prices")

    panel_titles += [
        "FCR-N capacity and price",
        "Battery stored energy",
        "Shared grid connection",
    ]

    for i, (ax, title) in enumerate(zip(axes, panel_titles)):
        ax.set_title(
            f"({chr(97 + i)}) {title}",
            loc="left",
            fontsize=10,
        )
        ax.grid(alpha=0.25)
        ax.set_xlim(0, hours[-1])

        handles, labels = ax.get_legend_handles_labels()

        if ax in price_axes:
            extra_handles, extra_labels = (
                price_axes[ax].get_legend_handles_labels()
            )
            handles += extra_handles
            labels += extra_labels

        if handles:
            legend_position = 1.14 if ax in price_axes else 1.02

            ax.legend(
                handles,
                labels,
                loc="upper left",
                bbox_to_anchor=(legend_position, 1),
                fontsize=8,
                frameon=False,
            )

    tick_step = max(2, int(hours[-1] / 12))
    grid_ax.set_xticks(
        range(0, int(hours[-1]) + 1, tick_step)
    )

    delivery_date = (
        da["timestamp_start"].iloc[0].strftime("%d %B %Y")
    )

    grid_label = (
        "with shared grid limits"
        if case.include_grid_limits
        else "without shared grid limits"
    )

    revenue_text = (
        f"Battery DA: {pyo.value(m.DARevenue):.2f} EUR | "
        f"FCR-N: {pyo.value(m.FCRRevenue):.2f} EUR | "
    )

    if case.include_mfrr_eam:
        revenue_text += (
            f"mFRR: {pyo.value(m.MFRRRevenue):.2f} EUR | "
        )

    revenue_text += (
        f"Hydro DA: {pyo.value(m.HydroDARevenue):.2f} EUR"
    )

    fig.suptitle(
        f"{case.case_name}\n"
        f"{delivery_date} | {grid_label}\n"
        f"{revenue_text}\n"
        f"Battery profit: {pyo.value(m.BatteryProfit):.2f} EUR | "
        f"Total profit: {pyo.value(m.Profit):.2f} EUR",
        fontsize=10,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "operation.png", dpi=300)
    fig.savefig(output_dir / "operation.pdf")

    #plt.show()
    plt.close(fig)




def plot_binding_constraints3(m, da, case, output_dir, tol=1e-6):
    """Plot constraint slack for the DA schedule and actual operation."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    periods = list(m.T)
    rows = []
    labels = []
    group_boundaries = []

    def add_row(label, slack_values, participating=None):
        states = []

        for i, slack in enumerate(slack_values):
            if slack < -tol:
                states.append(2)
            elif participating is not None and not participating[i]:
                states.append(3)
            elif abs(slack) <= tol:
                states.append(1)
            else:
                states.append(0)

        labels.append(label)
        rows.append(states)

    # Grid limits for actual operation and the DA schedule
    if case.include_grid_limits:
        add_row(
            "Grid export: actual",
            [m.GridExport[t].uslack() for t in periods],
        )
        add_row(
            "Grid import: actual",
            [m.GridImport[t].lslack() for t in periods],
        )

        if case.include_mfrr_eam:
            add_row(
                "Grid export: DA",
                [m.GridExportBaseline[t].uslack() for t in periods],
            )
            add_row(
                "Grid import: DA",
                [m.GridImportBaseline[t].lslack() for t in periods],
            )

    if case.include_fcr_n:
        if rows:
            group_boundaries.append(len(rows) - 0.5)

        # Power available for FCR-N
        add_row(
            "Upward power margin: DA",
            [m.FCRUpPower[t].uslack() for t in periods],
        )
        add_row(
            "Downward power margin: DA",
            [m.FCRDownPower[t].uslack() for t in periods],
        )

        if case.include_mfrr_eam:
            add_row(
                "Upward power margin: actual",
                [m.FCRUpPowerActual[t].uslack() for t in periods],
            )
            add_row(
                "Downward power margin: actual",
                [m.FCRDownPowerActual[t].uslack() for t in periods],
            )

        group_boundaries.append(len(rows) - 0.5)

        # Use the smaller slack at the start and end of each period
        add_row(
            "Upward energy buffer: actual",
            [
                min(
                    m.FCRUpEnergy[t, k].uslack()
                    for k in (0, 1)
                )
                for t in periods
            ],
        )
        add_row(
            "Downward energy buffer: actual",
            [
                min(
                    m.FCRDownEnergy[t, k].uslack()
                    for k in (0, 1)
                )
                for t in periods
            ],
        )

        if case.enforce_da_soc:
            add_row(
                "Upward energy buffer: DA",
                [
                    min(
                        m.FCRUpEnergyDA[t, k].uslack()
                        for k in (0, 1)
                    )
                    for t in periods
                ],
            )
            add_row(
                "Downward energy buffer: DA",
                [
                    min(
                        m.FCRDownEnergyDA[t, k].uslack()
                        for k in (0, 1)
                    )
                    for t in periods
                ],
            )

        group_boundaries.append(len(rows) - 0.5)

        # Repeat hourly FCR-N limits across their four quarter-hours
        fcr_active = [
            pyo.value(m.y_FCR[t // 4]) > 0.5
            for t in periods
        ]

        add_row(
            "FCR-N market-share limit",
            [m.FCRMarketVolume[t // 4].uslack() for t in periods],
            fcr_active,
        )
        add_row(
            "FCR-N minimum bid",
            [m.FCRMinimumBid[t // 4].uslack() for t in periods],
            fcr_active,
        )

    # Show mFRR bid limits when the direction is selected
    if case.include_mfrr_eam:
        if rows:
            group_boundaries.append(len(rows) - 0.5)

        for direction in ("up", "down"):
            active = [
                pyo.value(m.y_MFRR[t, direction]) > 0.5
                for t in periods
            ]

            add_row(
                f"mFRR {direction}: activation upper bound",
                [
                    m.MFRRParticipation[t, direction].uslack()
                    for t in periods
                ],
                active,
            )
            add_row(
                f"mFRR {direction}: minimum bid",
                [
                    m.MFRRMinimumBid[t, direction].uslack()
                    for t in periods
                ],
                active,
            )

    if not rows:
        return

    horizon_hours = len(periods) * case.delta_h

    colours = [
        "#FFF5FA",  # Positive slack
        "#A779B5",  # Binding
        "#C13564",  # Violation
        "#E2E2E2",  # No participation
    ]

    fig, ax = plt.subplots(
        figsize=(14, max(4.5, 0.4 * len(rows) + 2)),
        constrained_layout=True,
    )

    ax.imshow(
        rows,
        aspect="auto",
        interpolation="nearest",
        cmap=ListedColormap(colours),
        vmin=-0.5,
        vmax=3.5,
        extent=(
            0,
            horizon_hours,
            len(rows) - 0.5,
            -0.5,
        ),
    )

    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)

    tick_step = max(1, int(horizon_hours / 24))
    ax.set_xticks(
        range(0, int(horizon_hours) + 1, tick_step)
    )
    ax.tick_params(axis="x", labelsize=9)

    # Separate rows and groups
    for boundary in range(len(rows) + 1):
        ax.axhline(
            boundary - 0.5,
            color="#BBBBBB",
            linewidth=0.5,
        )

    for boundary in group_boundaries:
        ax.axhline(
            boundary,
            color="#777777",
            linewidth=1.2,
        )

    for hour in range(0, int(horizon_hours) + 1, tick_step):
        ax.axvline(
            hour,
            color="#B8A5B5",
            linewidth=0.6,
        )

    # Show quarter-hour boundaries for short horizons
    if len(periods) <= 192:
        for t in range(1, len(periods)):
            hour = t * case.delta_h

            if abs(hour - round(hour)) > 1e-8:
                ax.axvline(
                    hour,
                    color="#EADDE7",
                    linewidth=0.25,
                )

    delivery_date = (
        da["timestamp_start"].iloc[0].strftime("%d %B %Y")
    )

    ax.set_xlabel("Time from start [h]")
    ax.set_title(
        f"Binding constraints — {delivery_date}\n"
        "Energy buffers: checked at period start and end",
        fontsize=11,
    )

    legend_labels = [
        "Positive slack",
        "Binding",
        "Violation",
        "No participation",
    ]

    ax.legend(
        handles=[
            Patch(facecolor=colour, label=label)
            for colour, label in zip(colours, legend_labels)
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.09),
        ncol=4,
        frameon=False,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "binding_constraints.png", dpi=300)
    fig.savefig(output_dir / "binding_constraints.pdf")

    #plt.show()
    plt.close(fig)



def plot_binding_constraints2(
    m,
    da,
    case,
    output_dir,
    tol=1e-6,
    case_label=None,
):
    """
    Plot selected constraints for actual operation.

    Energy buffers are checked at both period boundaries.
    Market constraints are marked as inactive when the
    corresponding market is not selected.

    Time labels assume that the horizon starts at midnight.
    """
    output_dir = Path(output_dir)
    periods = list(m.T)

    if not periods:
        return

    labels = []
    rows = []
    group_boundaries = []

    def add_row(label, slack_values, participating=None):
        states = []

        for i, slack in enumerate(slack_values):
            slack = float(slack)

            if not np.isfinite(slack):
                raise ValueError(
                    f"Non-finite slack in '{label}', "
                    f"period {periods[i]}."
                )

            if slack < -tol:
                state = 2
            elif (
                participating is not None
                and not participating[i]
            ):
                state = 3
            elif abs(slack) <= tol:
                state = 1
            else:
                state = 0

            states.append(state)

        labels.append(label)
        rows.append(states)

    def start_group():
        if rows:
            group_boundaries.append(len(rows) - 0.5)

    # Shared grid limits: actual operation
    if case.include_grid_limits:
        add_row(
            "Grid export",
            [m.GridExport[t].uslack() for t in periods],
        )
        add_row(
            "Grid import",
            [m.GridImport[t].lslack() for t in periods],
        )

    if case.include_fcr_n:
        # Battery power margins, including FCR-N reservations
        start_group()

        if case.include_mfrr_eam:
            up_power = m.FCRUpPowerActual
            down_power = m.FCRDownPowerActual
        else:
            # Without mFRR, actual power equals DA power.
            up_power = m.FCRUpPower
            down_power = m.FCRDownPower

        add_row(
            "Battery upward power margin",
            [up_power[t].uslack() for t in periods],
        )
        add_row(
            "Battery downward power margin",
            [down_power[t].uslack() for t in periods],
        )

        # Energy buffers: minimum slack across start and end
        start_group()

        add_row(
            "FCR-N upward energy buffer",
            [
                min(
                    m.FCRUpEnergy[t, k].uslack()
                    for k in (0, 1)
                )
                for t in periods
            ],
        )
        add_row(
            "FCR-N downward energy buffer",
            [
                min(
                    m.FCRDownEnergy[t, k].uslack()
                    for k in (0, 1)
                )
                for t in periods
            ],
        )

        # Hourly FCR-N market limits
        start_group()

        fcr_active = [
            pyo.value(m.y_FCR[t // 4]) > 0.5
            for t in periods
        ]

        add_row(
            "FCR-N market-share limit",
            [
                m.FCRMarketVolume[t // 4].uslack()
                for t in periods
            ],
            participating=fcr_active,
        )
        add_row(
            "FCR-N minimum bid",
            [
                m.FCRMinimumBid[t // 4].uslack()
                for t in periods
            ],
            participating=fcr_active,
        )

    # mFRR market limits
    if case.include_mfrr_eam:
        start_group()

        for direction, name in (
            ("up", "upward"),
            ("down", "downward"),
        ):
            active = [
                pyo.value(m.y_MFRR[t, direction]) > 0.5
                for t in periods
            ]

            add_row(
                f"mFRR {name}: activation upper bound",
                [
                    m.MFRRParticipation[t, direction].uslack()
                    for t in periods
                ],
                participating=active,
            )
            add_row(
                f"mFRR {name}: minimum bid",
                [
                    m.MFRRMinimumBid[t, direction].uslack()
                    for t in periods
                ],
                participating=active,
            )

    if not rows:
        return

    # Identify the main case from its result folder.
    # An explicit case_label overrides this.
    if case_label is None:
        folder_name = output_dir.name.upper()

        if "COOPT" in folder_name:
            case_label = "Case C"
        elif "FIXEDHYDRO" in folder_name:
            case_label = (
                "Case B"
                if case.include_mfrr_eam
                else "Case A"
            )

    title_prefix = f"{case_label}: " if case_label else ""

    delivery_date = pd.Timestamp(
        da["timestamp_start"].iloc[0]
    ).strftime("%d %B %Y")

    colours = [
        "#F7F7F7",  # Positive slack
        "#7560A8",  # Binding
        "#C73557",  # Violation
        "#D5D5D5",  # No participation
    ]

    cmap = ListedColormap(colours)
    norm = BoundaryNorm(
        [-0.5, 0.5, 1.5, 2.5, 3.5],
        cmap.N,
    )

    horizon_hours = len(periods) * case.delta_h

    with plt.rc_context({
        "font.family": "serif",
        "font.size": 10,
    }):
        fig, ax = plt.subplots(
            figsize=(12, 0.36 * len(rows) + 2.0),
            constrained_layout=True,
        )

        ax.imshow(
            np.asarray(rows),
            aspect="auto",
            interpolation="nearest",
            cmap=cmap,
            norm=norm,
            extent=(
                0,
                horizon_hours,
                len(rows) - 0.5,
                -0.5,
            ),
        )

        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=10)
        ax.tick_params(axis="y", length=0, pad=8)

        # Time labels every three hours
        ticks = np.arange(
            0,
            horizon_hours + 1e-9,
            3.0,
        )

        if not np.isclose(ticks[-1], horizon_hours):
            ticks = np.append(ticks, horizon_hours)

        tick_labels = []
        for hour in ticks:
            total_minutes = round(hour * 60)
            hh, mm = divmod(total_minutes, 60)
            tick_labels.append(f"{hh:02d}:{mm:02d}")

        ax.set_xticks(ticks)
        ax.set_xticklabels(tick_labels)
        ax.tick_params(axis="x", labelsize=9)
        ax.set_xlim(0, horizon_hours)

        # Row separators
        for boundary in range(len(rows) + 1):
            ax.axhline(
                boundary - 0.5,
                color="#D0D0D0",
                linewidth=0.5,
            )

        # Constraint-group separators
        for boundary in group_boundaries:
            ax.axhline(
                boundary,
                color="#777777",
                linewidth=1.0,
            )

        # Hourly vertical guides
        for hour in np.arange(
            0,
            horizon_hours + 1e-9,
            1.0,
        ):
            ax.axvline(
                hour,
                color="#BBBBBB",
                linewidth=0.5,
                alpha=0.8,
            )

        ax.set_xlabel("Time of day", labelpad=7)
        ax.set_title(
            f"{title_prefix}"
            "Selected constraints for actual operation\n"
            f"{delivery_date}",
            fontsize=12,
            pad=12,
        )

        legend_labels = [
            "Positive slack",
            "Binding",
            "Violation",
            "No participation",
        ]

        ax.legend(
            handles=[
                Patch(facecolor=colour, label=label)
                for colour, label in zip(
                    colours, legend_labels
                )
            ],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
            ncol=4,
            frameon=False,
            fontsize=9,
        )

        output_dir.mkdir(parents=True, exist_ok=True)

        fig.savefig(
            output_dir / "binding_constraints.pdf",
            bbox_inches="tight",
        )
        fig.savefig(
            output_dir / "binding_constraints.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)



def plot_hydro_comparison(
    fixed_file,
    coopt_file,
    output_dir,
    export_limit=14.0,
    import_limit=2.0,
):
    """Compare fixed and cooptimised hydropower operation."""
    from pathlib import Path

    fixed = pd.read_excel(fixed_file, sheet_name="Operation")
    coopt = pd.read_excel(coopt_file, sheet_name="Operation")

    # Check that the results cover the same delivery periods.
    time_columns = ["timestamp_start", "timestamp_end"]

    if not fixed[time_columns].equals(coopt[time_columns]):
        raise ValueError(
            "The two result files must cover the same delivery periods."
        )

    start = pd.to_datetime(
        fixed["timestamp_start"],
        format="%d.%m.%Y %H:%M",
    )
    end = pd.to_datetime(
        fixed["timestamp_end"],
        format="%d.%m.%Y %H:%M",
    )

    # Time edges for the step plots [hours from start].
    hours = (
        (start - start.iloc[0]).dt.total_seconds() / 3600
    ).tolist()

    hours.append(
        (end.iloc[-1] - start.iloc[0]).total_seconds() / 3600
    )

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(11, 8),
        sharex=True,
        constrained_layout=True,
    )

    panels = [
        ("hydro_production_mw", "Hydropower production", "Power [MW]"),
        ("fcr_capacity_mw", "Battery FCR-N capacity", "Capacity [MW]"),
        ("grid_power_mw", "Net power at grid connection", "Power [MW]"),
    ]

    for ax, (column, title, ylabel) in zip(axes, panels):
        ax.stairs(
            fixed[column].to_numpy(),
            hours,
            color="tab:blue",
            linestyle="--",
            linewidth=1.6,
            label="Fixed hydropower schedule",
        )

        ax.stairs(
            coopt[column].to_numpy(),
            hours,
            color="tab:orange",
            linewidth=1.6,
            label="Cooptimised operation",
        )

        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.set_xlim(hours[0], hours[-1])

    axes[0].legend(loc="upper left", fontsize=9)

    # The grid limit applies to net power plus the reserved FCR margin.
    for data, colour in (
        (fixed, "tab:blue"),
        (coopt, "tab:orange"),
    ):
        upper = (
            data["grid_power_mw"] + 1.34 * data["fcr_capacity_mw"]
        )
        lower = (
            data["grid_power_mw"] - 1.34 * data["fcr_capacity_mw"]
        )

        axes[2].fill_between(
            hours,
            lower.tolist() + [lower.iloc[-1]],
            upper.tolist() + [upper.iloc[-1]],
            step="post",
            color=colour,
            alpha=0.12,
            label=f"FCR-N margin: {'fixed' if colour == 'tab:blue' else 'cooptimised'}",
        )

    axes[2].axhline(
        export_limit,
        color="black",
        linestyle=":",
        label="Grid limits",
    )
    axes[2].axhline(
        -import_limit,
        color="black",
        linestyle=":",
    )

    # Show the exact grid limits on the y-axis.
    ticks = [
        tick for tick in axes[2].get_yticks()
        if -import_limit < tick < export_limit
    ]

    axes[2].set_yticks(
        [-import_limit] + ticks + [export_limit]
    )

    axes[2].set_ylim(
        -import_limit - 0.8,
        export_limit + 0.8,
    )

    axes[2].legend(loc="upper left", fontsize=8)
    axes[2].set_xlabel("Time from start [h]")
    axes[2].set_xticks(range(0, int(hours[-1]) + 1, 2))

    date_label = start.iloc[0].strftime("%d November %Y")
    fig.suptitle(
        "Fixed hydropower schedule and cooptimised operation\n"
        + start.iloc[0].strftime("%d.%m.%Y"),
        fontsize=12,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output_dir / "hydro_comparison.png",
        dpi=300,
    )
    fig.savefig(
        output_dir / "hydro_comparison.pdf",
    )
    plt.close(fig)




def plot_market_conditions(da, fcr_prices, mfrr, output_dir):
    """Plot historical market inputs, independently of operating cases."""
    from pathlib import Path
    import numpy as np

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    n = len(da)
    hours = np.arange(n + 1) * 0.25
    fcr_hours = np.arange(len(fcr_prices) + 1)

    if n != 4 * len(fcr_prices):
        raise ValueError("Expected one FCR-N price per four DA periods.")

    date = da["timestamp_start"].iloc[0].strftime("%d %B %Y")

    with plt.rc_context({"font.family": "serif", "font.size": 10}):
        fig, axes = plt.subplots(
            3, 1,
            figsize=(10, 8),
            sharex=True,
            constrained_layout=True,
        )

        # Panel 1: Draw mFRR prices first
        axes[0].stairs(
            mfrr["price_up"],
            hours,
            label="mFRR up",
            color="#0072B2",
            linewidth=1.4,
            zorder=2,
            baseline=None,
        )
        axes[0].stairs(
            mfrr["price_down"],
            hours,
            label="mFRR down",
            color="#D55E00",
            linestyle="--",
            linewidth=1.4,
            zorder=2,
            baseline=None,
        )

        # Draw DA last so it remains visible where prices overlap
        axes[0].stairs(
            da["price_eur_per_mwh"].to_numpy(),
            hours,
            label="DA",
            color="black",
            linestyle=":",
            linewidth=2.2,
            zorder=5,
            baseline=None,
        )
        axes[0].set_ylabel("Energy price [EUR/MWh]")
        axes[0].set_title(
            "(a) DA and mFRR energy prices",
            loc="left",
        )

        # Panel 2: Hourly FCR-N capacity prices
        axes[1].stairs(
            fcr_prices,
            fcr_hours,
            label="FCR-N D-2",
            color="#009E73",
            linewidth=1.6,
            baseline=None,
        )
        axes[1].set_ylabel(r"Capacity price [EUR/(MW$\cdot$h)]")
        axes[1].set_title(
            "(b) FCR-N capacity prices",
            loc="left",
        )

        # Panel 3: Historical scheduled activation in NO3
        # Both directions are positive magnitudes, shown side by side.
        axes[2].bar(
            hours[:-1] + 0.0625,
            mfrr["sa_up"],
            width=0.12,
            label="Upward activation",
            color="#0072B2",
        )
        axes[2].bar(
            hours[:-1] + 0.1875,
            mfrr["sa_down"],
            width=0.12,
            label="Downward activation",
            color="#D55E00",
        )
        axes[2].set_ylabel("Activated power [MW]")
        axes[2].set_title(
            "(c) Historical scheduled mFRR activation",
            loc="left",
        )
        axes[2].set_ylim(bottom=0)

        # Shared time axis
        ticks = np.arange(0, hours[-1] + 0.001, 3)
        axes[2].set_xticks(
            ticks,
            [f"{int(h):02d}:00" for h in ticks],
        )
        axes[2].set_xlim(0, hours[-1])
        axes[2].set_xlabel("Time of day")

        for ax in axes:
            ax.grid(axis="y", alpha=0.25)
            ax.set_axisbelow(True)
            ax.margins(y=0.18)
            ax.legend(
                loc="upper left",
                ncol=3,
                frameon=False,
            )

        # Place DA first in the legend
        handles, labels = axes[0].get_legend_handles_labels()
        order = [2, 0, 1]
        axes[0].legend(
            [handles[i] for i in order],
            [labels[i] for i in order],
            loc="upper left",
            ncol=3,
            frameon=False,
        )

        fig.suptitle(f"Market conditions in NO3 — {date}")

        fig.savefig(output_dir / "market_conditions.pdf")
        fig.savefig(
            output_dir / "market_conditions.png",
            dpi=300,
        )
        plt.close(fig)



def summarise_market_conditions(
    da,
    fcr_prices,
    mfrr,
    mfrr_market_share=0.10,
    minimum_mfrr_bid=1.0,
):
    """Summarise market inputs before battery and grid constraints."""

    data = pd.DataFrame({
        "timestamp": da["timestamp_start"].reset_index(drop=True),
        "da_price": da["price_eur_per_mwh"].reset_index(drop=True),
        "price_up": mfrr["price_up"],
        "price_down": mfrr["price_down"],
        "sa_up": mfrr["sa_up"],
        "sa_down": mfrr["sa_down"],
    })

    # Price differences relative to DA [EUR/MWh]
    data["spread_up"] = data["price_up"] - data["da_price"]
    data["spread_down"] = data["da_price"] - data["price_down"]

    # Periods permitted by historical-volume and minimum-bid limits
    tolerance = 1e-8
    data["eligible_up"] = (
        mfrr_market_share * data["sa_up"]
        >= minimum_mfrr_bid - tolerance
    )
    data["eligible_down"] = (
        mfrr_market_share * data["sa_down"]
        >= minimum_mfrr_bid - tolerance
    )

    rows = []

    def add(metric, value, unit):
        rows.append({
            "Metric": metric,
            "Value": value,
            "Unit": unit,
        })

    add("DA minimum price", data["da_price"].min(), "EUR/MWh")
    add("DA maximum price", data["da_price"].max(), "EUR/MWh")
    add("FCR-N minimum price", min(fcr_prices), "EUR/(MW h)")
    add("FCR-N maximum price", max(fcr_prices), "EUR/(MW h)")
    add("Total periods", len(data), "periods")

    for direction, label in (
        ("up", "Upward"),
        ("down", "Downward"),
    ):
        spread = data[f"spread_{direction}"]
        eligible = data[f"eligible_{direction}"]
        positive_spread = spread > tolerance

        # Report all periods tied for the largest spread
        maximum = spread.max()
        maximum_times = data.loc[
            (spread - maximum).abs() <= tolerance,
            "timestamp",
        ].dt.strftime("%H:%M")

        add(f"{label}: maximum price spread", maximum, "EUR/MWh")
        add(
            f"{label}: time of maximum spread",
            ", ".join(maximum_times),
            "local time",
        )
        add(
            f"{label}: periods with positive spread",
            int(positive_spread.sum()),
            "periods",
        )
        add(
            f"{label}: periods meeting volume requirement",
            int(eligible.sum()),
            "periods",
        )
        add(
            f"{label}: periods meeting volume requirement "
            "and having positive spread",
            int((eligible & positive_spread).sum()),
            "periods",
        )

    summary = pd.DataFrame(rows)

    #print("\nMarket conditions summary")
    #print(summary.to_string(
        #index=False,
        #float_format=lambda value: f"{value:.2f}",
    #))

    return summary




def plot_market_participation_comparison(
    case_a_file,
    case_b_file,
    output_dir,
    batt,
    fcr_energy_hours=1.0,
):
    """Create an A–B comparison and a separate DA–mFRR figure."""
    from pathlib import Path
    import numpy as np

    a = pd.read_excel(case_a_file, sheet_name="Operation")
    b = pd.read_excel(case_b_file, sheet_name="Operation")

    for column in ("timestamp_start", "timestamp_end"):
        if not a[column].equals(b[column]):
            raise ValueError(
                "Cases A and B must cover the same delivery periods."
            )

    n = len(a)
    if n != 96:
        raise ValueError("Expected 96 periods for the selected day.")

    hours = np.arange(n + 1) * 0.25
    centres = hours[:-1] + 0.125
    ticks = np.arange(0, 25, 3)
    tick_labels = [f"{int(h):02d}:00" for h in ticks]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    colours = {
        "charge": "#0072B2",
        "discharge": "#D55E00",
        "fcr": "#7B3294",
        "energy": "#009E73",
    }

    def format_time_axis(ax):
        ax.set_xlim(0, 24)
        ax.set_xticks(ticks, tick_labels)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)

    def save_figure(fig, filename):
        for extension in ("pdf", "png"):
            fig.savefig(
                output_dir / f"{filename}.{extension}",
                dpi=300,
            )
        plt.close(fig)

    with plt.rc_context({
        "font.family": "serif",
        "font.size": 10,
    }):

        # ----------------------------------------------------------
        # Figure 1: Comparison of actual operation in Cases A and B
        # ----------------------------------------------------------
        fig = plt.figure(
            figsize=(12, 8.5),
            constrained_layout=True,
        )

        gs = fig.add_gridspec(
            4, 2,
            height_ratios=[0.16, 1, 1, 1.2],
        )

        headings = (
            "Case A: DA + FCR-N",
            "Case B: DA + FCR-N + mFRR EAM",
        )

        for col, heading in enumerate(headings):
            heading_ax = fig.add_subplot(gs[0, col])
            heading_ax.axis("off")
            heading_ax.text(
                0.5,
                0.5,
                heading,
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
            )

        axes = []
        for row in range(3):
            left = fig.add_subplot(
                gs[row + 1, 0],
                sharex=axes[0][0] if axes else None,
            )
            right = fig.add_subplot(
                gs[row + 1, 1],
                sharex=left,
                sharey=left,
            )
            axes.append((left, right))

        panel_labels = [
            ("(a)", "(b)"),
            ("(c)", "(d)"),
            ("(e)", "(f)"),
        ]

        for col, data in enumerate((a, b)):
            power_ax = axes[0][col]
            fcr_ax = axes[1][col]
            energy_ax = axes[2][col]

            # Actual charging and discharging
            power_ax.bar(
                centres,
                -data["charge_mw"].clip(lower=0),
                width=0.25,
                color=colours["charge"],
                label="Charging",
            )
            power_ax.bar(
                centres,
                data["discharge_mw"].clip(lower=0),
                width=0.25,
                color=colours["discharge"],
                label="Discharging",
            )
            power_ax.axhline(
                0,
                color="black",
                linewidth=0.6,
            )
            power_ax.set_ylim(
                -1.1 * batt.P_ch_max,
                1.1 * batt.P_dis_max,
            )
            power_ax.set_title(
                f"{panel_labels[0][col]} Actual battery operation",
                loc="left",
            )

            # Reserved FCR-N capacity
            reserve = data["fcr_capacity_mw"].to_numpy()

            fcr_ax.stairs(
                reserve,
                hours,
                baseline=None,
                color=colours["fcr"],
                linewidth=1.5,
                label="FCR-N capacity",
            )
            fcr_ax.set_title(
                f"{panel_labels[1][col]} FCR-N reservation",
                loc="left",
            )

            # Stored energy at period boundaries
            energy = np.r_[
                data["energy_start_mwh"].iloc[0],
                data["energy_end_mwh"].to_numpy(),
            ]

            # Energy range permitted by each period's reservation
            lower = (
                batt.E_min
                + reserve * fcr_energy_hours / batt.eta_dis
            )
            upper = (
                batt.E_max
                - batt.eta_ch * reserve * fcr_energy_hours
            )

            lower_edges = np.r_[lower, lower[-1]]
            upper_edges = np.r_[upper, upper[-1]]

            energy_ax.fill_between(
                hours,
                lower_edges,
                upper_edges,
                step="post",
                color="0.90",
                label="Range with FCR-N",
            )

            for boundary in (lower_edges, upper_edges):
                energy_ax.step(
                    hours,
                    boundary,
                    where="post",
                    color="0.5",
                    linestyle="--",
                    linewidth=0.8,
                )

            energy_ax.plot(
                hours,
                energy,
                color=colours["energy"],
                linewidth=1.5,
                label="Stored energy",
            )

            energy_ax.axhline(
                batt.E_min,
                color="black",
                linestyle=":",
                linewidth=0.9,
                label="Energy limits",
            )
            energy_ax.axhline(
                batt.E_max,
                color="black",
                linestyle=":",
                linewidth=0.9,
            )

            energy_ax.set_ylim(
                0,
                batt.E_max + 0.15,
            )
            energy_ax.set_title(
                f"{panel_labels[2][col]} Battery stored energy",
                loc="left",
                pad=32,
            )

        maximum_fcr = max(
            a["fcr_capacity_mw"].max(),
            b["fcr_capacity_mw"].max(),
        )
        axes[1][0].set_ylim(
            0,
            max(0.1, maximum_fcr * 1.15),
        )

        axes[0][0].set_ylabel("Battery power [MW]")
        axes[1][0].set_ylabel("FCR-N capacity [MW]")
        axes[2][0].set_ylabel("Stored energy [MWh]")

        for row in axes:
            for ax in row:
                format_time_axis(ax)

            row[1].tick_params(labelleft=False)

        for row in axes[:2]:
            for ax in row:
                ax.tick_params(labelbottom=False)

        for ax in axes[2]:
            ax.set_xlabel("Time of day")

        # Legends apply to both columns
        axes[0][0].legend(
            loc="upper right",
            frameon=False,
            fontsize=8,
            ncol=2,
        )
        axes[1][0].legend(
            loc="upper right",
            frameon=False,
            fontsize=8,
        )
        axes[2][0].legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=3,
            frameon=False,
            fontsize=8,
        )

        save_figure(
            fig,
            "market_participation_comparison",
        )

        # ----------------------------------------------------------
        # Figure 2: DA–mFRR coordination in Case B
        # ----------------------------------------------------------
        fig, ax = plt.subplots(
            figsize=(10, 3.8),
            constrained_layout=True,
        )

        ax.stairs(
            b["da_power_mw"].to_numpy(),
            hours,
            baseline=None,
            color="black",
            linestyle="--",
            linewidth=1.3,
            label="DA schedule",
        )
        ax.stairs(
            b["mfrr_up_mw"].to_numpy(),
            hours,
            baseline=None,
            color=colours["discharge"],
            linewidth=1.3,
            label="Upward mFRR",
        )
        ax.stairs(
            b["battery_actual_power_mw"].to_numpy(),
            hours,
            baseline=None,
            color=colours["energy"],
            linewidth=1.7,
            label="Actual battery power",
        )

        # Draw last so downward activation remains visible
        ax.stairs(
            -b["mfrr_down_mw"].to_numpy(),
            hours,
            baseline=None,
            color=colours["charge"],
            linestyle=":",
            linewidth=2.2,
            zorder=5,
            label="Downward mFRR",
        )

        ax.axhline(
            0,
            color="0.5",
            linewidth=0.6,
            zorder=0,
        )
        ax.set_title(
            "Case B: DA schedule and mFRR activation",
            loc="left",
        )
        ax.set_ylabel("Power [MW]")
        ax.set_xlabel("Time of day")

        format_time_axis(ax)
        ax.margins(y=0.25)

        # Consistent legend order
        handles, labels = ax.get_legend_handles_labels()
        order = [0, 1, 3, 2]

        ax.legend(
            [handles[i] for i in order],
            [labels[i] for i in order],
            loc="upper right",
            frameon=False,
            fontsize=9,
            ncol=2,
        )

        save_figure(
            fig,
            "case_b_da_mfrr_coordination",
        )




def plot_joint_optimisation_comparison(
    case_b_file,
    case_c_file,
    output_dir,
    export_limit_mw=14.0,
    import_limit_mw=2.0,
    fcr_power_factor=1.34,
):
    """
    Compare Cases B and C using saved Operation sheets.

    Dashed lines: Case B
    Solid lines: Case C

    Shaded grid ranges include the power margin reserved
    for FCR-N in both directions.
    """
    b = pd.read_excel(case_b_file, sheet_name="Operation")
    c = pd.read_excel(case_c_file, sheet_name="Operation")

    required = [
        "timestamp_start",
        "timestamp_end",
        "hydro_production_mw",
        "battery_actual_power_mw",
        "fcr_capacity_mw",
        "grid_power_mw",
    ]

    for name, data in [("Case B", b), ("Case C", c)]:
        missing = [
            column for column in required
            if column not in data.columns
        ]
        if missing:
            raise ValueError(
                f"{name}: missing columns {missing}"
            )

    def parse_time(values):
        return pd.to_datetime(
            values,
            format="%d.%m.%Y %H:%M",
        )

    starts_b = parse_time(b["timestamp_start"])
    starts_c = parse_time(c["timestamp_start"])
    ends_b = parse_time(b["timestamp_end"])
    ends_c = parse_time(c["timestamp_end"])

    if (
        not starts_b.equals(starts_c)
        or not ends_b.equals(ends_c)
    ):
        raise ValueError(
            "Cases B and C must cover the same periods."
        )

    origin = starts_b.iloc[0].normalize()

    edges = np.r_[
        (starts_b - origin).dt.total_seconds().to_numpy()
        / 3600,
        (ends_b.iloc[-1] - origin).total_seconds() / 3600,
    ]

    if (
        np.any(np.diff(edges) <= 0)
        or not np.allclose(
            (
                starts_b.iloc[1:].reset_index(drop=True)
                - ends_b.iloc[:-1].reset_index(drop=True)
            ).dt.total_seconds(),
            0,
        )
    ):
        raise ValueError(
            "Operating periods must be ordered and contiguous."
        )

    colours = {
        "hydro": "#0072B2",
        "battery": "#009E73",
        "fcr": "#7B3294",
        "grid": "#0072B2",
        "margin_b": "#0072B2",
        "margin_c": "#E69F00",
    }

    def plot_pair(ax, column, colour):
        # Draw Case B last so its dashed line remains visible
        # when the two profiles overlap.
        ax.stairs(
            c[column].to_numpy(dtype=float),
            edges,
            baseline=None,
            color=colour,
            linestyle="-",
            linewidth=1.7,
            zorder=3,
        )
        ax.stairs(
            b[column].to_numpy(dtype=float),
            edges,
            baseline=None,
            color=colour,
            linestyle="--",
            linewidth=1.5,
            zorder=4,
        )

    with plt.rc_context({
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
    }):
        fig, axes = plt.subplots(
            4,
            1,
            figsize=(10, 9),
            sharex=True,
            constrained_layout=True,
            gridspec_kw={
                "height_ratios": [1, 1, 0.85, 1.15],
            },
        )

        # (a) Hydropower production
        plot_pair(
            axes[0],
            "hydro_production_mw",
            colours["hydro"],
        )

        axes[0].set_title(
            "(a) Hydropower production",
            loc="left",
        )
        axes[0].set_ylabel("Power [MW]")

        hydro_peak = max(
            b["hydro_production_mw"].max(),
            c["hydro_production_mw"].max(),
        )
        axes[0].set_ylim(
            0,
            max(1.12 * hydro_peak, 0.1),
        )

        # Case legend applies to all panels.
        axes[0].legend(
            handles=[
                Line2D(
                    [0], [0],
                    color="#333333",
                    linestyle="--",
                    linewidth=1.5,
                    label="Case B: fixed hydropower",
                ),
                Line2D(
                    [0], [0],
                    color="#333333",
                    linestyle="-",
                    linewidth=1.7,
                    label="Case C: joint optimisation",
                ),
            ],
            loc="upper left",
            frameon=False,
            fontsize=10,
            handlelength=3.5,
        )

        # (b) Actual battery power
        plot_pair(
            axes[1],
            "battery_actual_power_mw",
            colours["battery"],
        )

        axes[1].set_title(
            "(b) Actual battery operation",
            loc="left",
        )
        axes[1].set_ylabel("Battery power [MW]")
        axes[1].axhline(
            0,
            color="#777777",
            linewidth=0.7,
            zorder=1,
        )

        battery_peak = max(
            b["battery_actual_power_mw"].abs().max(),
            c["battery_actual_power_mw"].abs().max(),
            0.1,
        )
        axes[1].set_ylim(
            -1.12 * battery_peak,
            1.12 * battery_peak,
        )

        # (c) FCR-N reservation
        plot_pair(
            axes[2],
            "fcr_capacity_mw",
            colours["fcr"],
        )

        axes[2].set_title(
            "(c) FCR-N reservation",
            loc="left",
        )
        axes[2].set_ylabel("FCR-N capacity [MW]")

        fcr_peak = max(
            b["fcr_capacity_mw"].max(),
            c["fcr_capacity_mw"].max(),
        )
        axes[2].set_ylim(
            0,
            max(1.15 * fcr_peak, 0.1),
        )

        # (d) Actual grid exchange and FCR-N margins
        ax = axes[3]

        for data, colour, label in [
            (
                b,
                colours["margin_b"],
                "FCR-N margin: Case B",
            ),
            (
                c,
                colours["margin_c"],
                "FCR-N margin: Case C",
            ),
        ]:
            power = data["grid_power_mw"].to_numpy(
                dtype=float
            )
            margin = (
                fcr_power_factor
                * data["fcr_capacity_mw"].to_numpy(
                    dtype=float
                )
            )

            lower = power - margin
            upper = power + margin

            ax.fill_between(
                edges,
                np.r_[lower, lower[-1]],
                np.r_[upper, upper[-1]],
                step="post",
                color=colour,
                alpha=0.15,
                linewidth=0,
                label=label,
                zorder=1,
            )

        plot_pair(
            ax,
            "grid_power_mw",
            colours["grid"],
        )

        ax.axhline(
            export_limit_mw,
            color="black",
            linestyle=":",
            linewidth=1.2,
            label="Grid limits",
            zorder=5,
        )
        ax.axhline(
            -import_limit_mw,
            color="black",
            linestyle=":",
            linewidth=1.2,
            zorder=5,
        )
        ax.axhline(
            0,
            color="#777777",
            linewidth=0.6,
            zorder=1,
        )

        # Extra title spacing leaves room for the legend
        # above the plotting area.
        ax.set_title(
            "(d) Actual power at the grid connection",
            loc="left",
            pad=32,
        )
        ax.set_ylabel("Power [MW]")
        ax.set_ylim(
            -import_limit_mw - 0.8,
            export_limit_mw + 1.0,
        )

        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=3,
            frameon=False,
            fontsize=9,
            handlelength=2.5,
            columnspacing=1.5,
        )

        # Common formatting
        for ax in axes:
            ax.set_axisbelow(True)
            ax.grid(
                axis="y",
                color="#E5E5E5",
                linewidth=0.6,
            )
            ax.tick_params(
                axis="both",
                labelsize=9,
            )
            ax.set_xlim(edges[0], edges[-1])

        ticks = np.arange(
            edges[0],
            edges[-1] + 1e-9,
            3.0,
        )

        if not np.isclose(ticks[-1], edges[-1]):
            ticks = np.append(ticks, edges[-1])

        tick_labels = []
        for hour in ticks:
            hh, mm = divmod(round(hour * 60), 60)
            tick_labels.append(f"{hh:02d}:{mm:02d}")

        axes[-1].set_xticks(ticks)
        axes[-1].set_xticklabels(tick_labels)
        axes[-1].set_xlabel("Time of day")

        output_dir = Path(output_dir)
        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        for extension in ("pdf", "png"):
            fig.savefig(
                output_dir
                / f"joint_optimisation_comparison.{extension}",
                dpi=300,
                bbox_inches="tight",
            )

        plt.close(fig)




def plot_sensitivity(results_dir):
    results_dir = Path(results_dir)
    summary = pd.read_excel(
        results_dir / "sensitivity_results.xlsx",
        sheet_name="Summary",
    )
    base = summary.loc[summary["parameter"] == "base"]

    grid_panels = [
        ("P_import_max", "import_limit_mw", "Import limit [MW]"),
        ("P_export_max", "export_limit_mw", "Export limit [MW]"),
    ]
    market_panels = [
        ("fcr_market_share", "fcr_market_share_pct", "FCR-N participation limit [%]"),
        ("mfrr_market_share", "mfrr_market_share_pct", "mFRR participation limit [%]"),
    ]

    figures = [
        ("sensitivity_grid_limits.pdf", grid_panels),
        ("sensitivity_market_participation.pdf", market_panels),
    ]

    colour = "#155979"

    for filename, panels in figures:
        fig, axes = plt.subplots(
            1, 2, figsize=(7.3, 2.8), sharey=True, layout="constrained"
        )

        for ax, (parameter, x_column, x_label) in zip(axes, panels):
            scenarios = summary.loc[summary["parameter"] == parameter]
            data = pd.concat([scenarios, base]).sort_values(x_column)
            x = data[x_column]

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#e5e8eb", linewidth=0.7)
            ax.axhline(0, color="#6b7280", linestyle="--", linewidth=0.9)

            ax.plot(x, data["profit_change_eur"], "o-", color=colour, markersize=4)
            ax.scatter(
                base[x_column], base["profit_change_eur"],
                facecolor="white", edgecolor=colour, s=34, zorder=4,
            )

            ax.set_xticks(x, [f"{value:g}" for value in x])
            ax.set_xlabel(x_label)

        fig.supylabel("Change in profit [EUR]", fontsize=10)
        fig.savefig(results_dir / filename)
        plt.close(fig)



def plot_fcr_dispatch_sensitivity(results_dir):
    results_dir = Path(results_dir)
    summary = pd.read_excel(
        results_dir / "sensitivity_results.xlsx",
        sheet_name="Summary",
    )

    data = summary.loc[
        summary["parameter"].isin(["base", "fcr_market_share"])
    ].sort_values("fcr_market_share_pct")

    positions = list(range(len(data)))
    labels = [
        f"{share:g} (base)" if parameter == "base" else f"{share:g}"
        for share, parameter in zip(
            data["fcr_market_share_pct"], data["parameter"]
        )
    ]

    fig, (ax_fcr, ax_mfrr) = plt.subplots(
        1, 2, figsize=(7.3, 3.1), layout="constrained"
    )

    ax_fcr.bar(positions, data["fcr_reserved_mw_h"], width=0.55, color="#155979")
    ax_fcr.set_ylabel("FCR-N capacity reserved [MW·h]")

    width = 0.32
    ax_mfrr.bar(
        [x - width / 2 for x in positions],
        data["mfrr_up_mwh"],
        width=width, color="#155979", label="Upward",
    )
    ax_mfrr.bar(
        [x + width / 2 for x in positions],
        data["mfrr_down_mwh"],
        width=width, color="#a35326", label="Downward",
    )
    ax_mfrr.set_ylabel("mFRR activation [MWh]")
    ax_mfrr.legend(frameon=False)

    for ax in (ax_fcr, ax_mfrr):
        ax.set_xticks(positions, labels)
        ax.set_xlabel("FCR-N participation limit [%]")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e5e8eb", linewidth=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.savefig(results_dir / "sensitivity_fcr_dispatch.pdf")
    plt.close(fig)
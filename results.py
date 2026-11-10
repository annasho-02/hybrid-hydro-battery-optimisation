from dataclasses import asdict

import matplotlib.pyplot as plt
import pandas as pd
import pyomo.environ as pyo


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
            "hydro_production_mw": pyo.value(m.p_hydro_fixed[t]),
            "grid_power_mw": pyo.value(m.p_grid[t]),
            "energy_start_mwh": pyo.value(m.e[t]),
            "energy_end_mwh": pyo.value(m.e[t + 1]),
            "fcr_capacity_mw": pyo.value(m.r_FCR[t // 4]),
            "fcr_price_eur_per_mw_h": pyo.value(m.lambda_FCR[t // 4]),
            "fcr_market_volume_mw": pyo.value(m.FCRVolume[t // 4]),
            "fcr_market_limit_mw": pyo.value(m.fcr_market_share * m.FCRVolume[t // 4]),
        })

    operation = pd.DataFrame(rows)

    summary = pd.DataFrame({
        "metric": [
            "case_name",
            "battery_da_revenue_eur",
            "hydro_da_revenue_eur",
            "total_da_revenue_eur",
            "fcr_revenue_eur",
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
            pyo.value(m.GridCost),
            pyo.value(m.DegradationCost),
            pyo.value(m.BatteryProfit),
            pyo.value(m.Profit),
        ],
    })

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
    }

    hourly_constraints = {
        "FCRMinimumBid", "FCRParticipation",
        "FCRMarketVolume",
    }

    energy_constraints = {
        "FCRUpEnergy", "FCRDownEnergy",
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

        elif name == "InitSOC":
            time_index = 0
            column = name

        elif name == "TerminalSOC":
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
        fill=True, alpha=0.7, label="DA charging",
    )
    axes[1].stairs(
        discharging, hours,
        color="tab:orange",
        fill=True, alpha=0.7, label="DA discharging",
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
        pyo.value(m.p_hydro_fixed[t]) for t in m.T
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
        label="Scheduled grid power",
        zorder=3,
    )

    # Draw hydropower above the shading and grid-power curve
    axes[4].stairs(
        hydro_power,
        hours,
        color="tab:blue",
        linestyle="--",
        linewidth=2,
        label="Fixed hydropower",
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
        "(b) Battery DA schedule",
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

    plt.show()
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

    plt.show()
    plt.close(fig)
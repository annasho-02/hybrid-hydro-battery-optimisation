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
            "da_revenue_eur",
            "fcr_revenue_eur",
            "grid_cost_eur",
            "degradation_cost_eur",
            "profit_eur",
        ],
        "value": [
            case.case_name,
            pyo.value(m.DARevenue),
            pyo.value(m.FCRRevenue),
            pyo.value(m.GridCost),
            pyo.value(m.DegradationCost),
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



def plot_results1(m, batt, case, output_dir):
    """Plot prices, DA operation, FCR-N capacity and stored energy."""
    hours = [t * case.delta_h for t in range(len(m.T) + 1)]

    prices = [pyo.value(m.lambda_DA[t]) for t in m.T]
    charging = [-pyo.value(m.p_ch[t]) for t in m.T]
    discharging = [pyo.value(m.p_dis[t]) for t in m.T]
    energy = [pyo.value(m.e[t]) for t in m.E]

    # Repeat each hourly reserve value for its four DA periods
    reserve = [pyo.value(m.r_FCR[t // 4]) for t in m.T]

    power_factor = pyo.value(m.fcr_power_factor)
    duration = pyo.value(m.fcr_energy_hours)

    # Available DA power after reserving FCR-N capacity
    upper_power = [
        batt.P_dis_max - power_factor * r for r in reserve
    ]
    lower_power = [
        -batt.P_ch_max + power_factor * r for r in reserve
    ]

    # Required energy buffers
    lower_energy = [
        batt.E_min + r * duration / batt.eta_dis for r in reserve
    ]
    upper_energy = [
        batt.E_max - batt.eta_ch * r * duration for r in reserve
    ]

    fig, axes = plt.subplots(
        4, 1,
        figsize=(11, 11),
        sharex=True,
        constrained_layout=True,
    )

    # 1. Day-ahead prices
    axes[0].stairs(prices, hours, color="black")
    axes[0].set_ylabel("DA price\n[EUR/MWh]")

    # 2. DA charging and discharging
    axes[1].stairs(
        charging, hours,
        fill=True, alpha=0.7, label="DA charging"
    )
    axes[1].stairs(
        discharging, hours,
        fill=True, alpha=0.7, label="DA discharging"
    )
    axes[1].stairs(
        upper_power, hours,
        color="grey", linestyle="--", label="Available DA limits"
    )
    axes[1].stairs(
        lower_power, hours,
        color="grey", linestyle="--"
    )
    axes[1].axhline(0, color="black", linewidth=0.7)
    axes[1].set_ylabel("Power [MW]")
    axes[1].legend(loc="upper right")

    # 3. Reserved FCR-N capacity, not activated power
    axes[2].stairs(
        reserve, hours,
        color="tab:purple", label="FCR-N capacity"
    )
    axes[2].set_ylim(bottom=0)
    axes[2].set_ylabel("FCR-N [MW]")
    axes[2].legend(loc="upper right")

    # 4. Stored energy and required buffers
    axes[3].plot(
        hours, energy,
        color="tab:green", label="Stored energy"
    )
    axes[3].axhline(
        batt.E_min,
        color="grey", linestyle=":", label="Battery energy limits"
    )
    axes[3].axhline(
        batt.E_max,
        color="grey", linestyle=":"
    )

    if case.include_fcr_n:
        axes[3].stairs(
            lower_energy, hours,
            color="tab:red", linestyle="--",
            label="FCR-N energy limits"
        )
        axes[3].stairs(
            upper_energy, hours,
            color="tab:red", linestyle="--"
        )

    axes[3].set_ylabel("Stored energy\n[MWh]")
    axes[3].set_xlabel("Time [h]")
    axes[3].legend(loc="upper right")

    for ax in axes:
        ax.grid(alpha=0.3)
        ax.set_xlim(0, hours[-1])

    fig.suptitle(
        f"{case.case_name} — profit: {pyo.value(m.Profit):.2f} EUR"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "operation.png", dpi=300)
    fig.savefig(output_dir / "operation.pdf")

    plt.show()
    plt.close(fig)





def plot_results(m, batt, case, output_dir):
    """Plot prices, battery operation and FCR-N reserves."""
    hours = [t * case.delta_h for t in range(len(m.T) + 1)]

    da_prices = [pyo.value(m.lambda_DA[t]) for t in m.T]
    charging = [-pyo.value(m.p_ch[t]) for t in m.T]
    discharging = [pyo.value(m.p_dis[t]) for t in m.T]
    energy = [pyo.value(m.e[k]) for k in m.E]

    # Repeat hourly FCR-N values for the four DA periods
    reserve = [pyo.value(m.r_FCR[t // 4]) for t in m.T]
    fcr_prices = [pyo.value(m.lambda_FCR[t // 4]) for t in m.T]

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
        4, 1,
        figsize=(11, 11),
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
        color="grey", linestyle="--", label="Available DA limits",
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
    axes[2].set_ylim(bottom=0)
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
            color="tab:red", alpha=0.15,
            label="Allowed energy range with FCR-N",
        )
        axes[3].stairs(
            lower_energy, hours,
            color="tab:red", linestyle="--", linewidth=1,
        )
        axes[3].stairs(
            upper_energy, hours,
            color="tab:red", linestyle="--", linewidth=1,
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
    axes[3].set_xlabel("Time [h]")
    axes[3].set_xticks(range(0, 25, 2))
    axes[3].legend(loc="upper right")

    for ax in axes:
        ax.grid(alpha=0.3)
        ax.set_xlim(0, hours[-1])

    fig.suptitle(
        f"{case.case_name}\n"
        f"DA revenue: {pyo.value(m.DARevenue):.2f} EUR | "
        f"FCR-N revenue: {pyo.value(m.FCRRevenue):.2f} EUR | "
        f"Profit: {pyo.value(m.Profit):.2f} EUR"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "operation.png", dpi=300)
    fig.savefig(output_dir / "operation.pdf")

    plt.show()
    plt.close(fig)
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


def save_results(summary, operation, inputs, output_dir):
    """Save results and input settings to Excel."""
    output_dir.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(output_dir / "results.xlsx") as writer:
        summary.to_excel(writer, sheet_name="Summary", index=False)
        operation.to_excel(writer, sheet_name="Operation", index=False)
        inputs.to_excel(writer, sheet_name="Inputs", index=False)


def plot_results(m, batt, case, output_dir):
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
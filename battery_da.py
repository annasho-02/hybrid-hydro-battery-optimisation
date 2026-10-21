from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyomo.environ as pyo
import matplotlib.pyplot as plt


# BATTERY PARAMETERS

    #2 MW / 2 MWh = 1 hour battery (nominal capacity) - from ANEO
@dataclass
class BatteryParams:
    # Power limits [MW]
    P_ch_max: float = 2.0
    P_dis_max: float = 2.0

    # Energy limits and initial energy [MWh]
    E_min: float = 0.2
    E_max: float = 1.8
    e_init: float = 1.0

    # Efficiencies [-]
    eta_ch: float = 0.98
    eta_dis: float = 0.98

    # Costs [EUR/MWh]
    # Start with zero costs to test only arbitrage.
    grid_tariff: float = 0        # Assumed to apply only to charging energy drawn from the grid.
    degr_cost_per_mwh: float = 0



# LOAD DAY-AHEAD PRICES

def load_da_prices(file_path: Path) -> list[float]:
    df = pd.read_excel(
        file_path,
        sheet_name="1",
        skiprows=7,
        header=None,
        usecols="A:B",
        names=["period", "price"],
    )

    prices = pd.to_numeric(df["price"], errors="raise")

    return prices.tolist()



# BUILD MODEL

def build_da_model(
    prices: list[float],
    batt: BatteryParams,
    delta_h: float = 0.25,
) -> pyo.ConcreteModel:

    T = len(prices)

    m = pyo.ConcreteModel("BATTERY_DA")


    # Sets
    m.T = pyo.RangeSet(0, T - 1)        #delivery peridods
    m.E = pyo.RangeSet(0, T)            #time points marking start and end points of delivery periods


    # Parameters
    m.lambda_DA = pyo.Param(
        m.T,
        initialize={t: float(price) for t, price in enumerate(prices)},
        within=pyo.Reals,
    )
    m.delta_h = pyo.Param(initialize=delta_h)


    # Decision variables
    m.p_DA = pyo.Var(m.T, domain=pyo.Reals)
    m.p_ch = pyo.Var(m.T, domain=pyo.NonNegativeReals)
    m.p_dis = pyo.Var(m.T, domain=pyo.NonNegativeReals)
    m.e = pyo.Var(m.E, domain=pyo.Reals)
    # m.u = pyo.Var(m.T, domain=pyo.Binary)         Foreløpig utelatt.


    # Constraints
    # Eq. (2): DA schedule equals physical net power.
    def power_link_rule(m, t):
        return m.p_DA[t] == m.p_dis[t] - m.p_ch[t]

    m.PowerLink = pyo.Constraint(m.T, rule=power_link_rule)

    # Eq. (3): Energy balance.
    def soc_rule(m, t):
        return (
            m.e[t + 1]
            == m.e[t]
            + batt.eta_ch * m.p_ch[t] * m.delta_h
            - m.p_dis[t] * m.delta_h / batt.eta_dis
        )

    m.SOC = pyo.Constraint(m.T, rule=soc_rule)

    # Eq. (4): Stored energy limits.
    def energy_limits_rule(m, t):
        return pyo.inequality(batt.E_min, m.e[t], batt.E_max)

    m.EnergyLimits = pyo.Constraint(m.E, rule=energy_limits_rule)

    # Eq. (5): Charging limit. Foreløpig utelatt. 
    #def charging_rule(m, t):
        #return m.p_ch[t] <= batt.P_ch_max * (1 - m.u[t])

    #m.NoSimCh = pyo.Constraint(m.T, rule=charging_rule)

    # Eq. (6): Discharging limit.
    #def discharging_rule(m, t):
        #return m.p_dis[t] <= batt.P_dis_max * m.u[t]

    #m.NoSimDis = pyo.Constraint(m.T, rule=discharging_rule)

    # Charging power limit
    def charging_rule(m, t):
        return m.p_ch[t] <= batt.P_ch_max

    m.ChargingLimit = pyo.Constraint(m.T, rule=charging_rule)


    # Discharging power limit
    def discharging_rule(m, t):
        return m.p_dis[t] <= batt.P_dis_max

    m.DischargingLimit = pyo.Constraint(m.T, rule=discharging_rule)


    # Eqs. (9) and (10): Initial and terminal energy.
    m.InitSOC = pyo.Constraint(expr=m.e[0] == batt.e_init)
    m.TerminalSOC = pyo.Constraint(expr=m.e[T] == batt.e_init)


    #Objective function
    m.Profit = pyo.Expression(
        expr=sum(
            m.delta_h
            * (
                m.lambda_DA[t] * m.p_DA[t]
                - batt.grid_tariff * m.p_ch[t]
                - batt.degr_cost_per_mwh * (m.p_ch[t] + m.p_dis[t])
            )
            for t in m.T
        )
    )

    m.Obj = pyo.Objective(
        expr=m.Profit,
        sense=pyo.maximize,
    )

    return m



# SOLVE MODEL

def solve_model(m: pyo.ConcreteModel):
    solver = pyo.SolverFactory("gurobi_direct")
    result = solver.solve(m, tee=True)

    if (
        result.solver.termination_condition
        != pyo.TerminationCondition.optimal
    ):
        raise RuntimeError(
            "The model was not solved to optimality: "
            f"{result.solver.termination_condition}"
        )

    return result



# DISPLAY RESULTS

def print_results(m: pyo.ConcreteModel):
    rows = []

    for t in m.T:
        rows.append(
            {
                "Period": t,
                "DA price [EUR/MWh]": pyo.value(m.lambda_DA[t]),
                "Charge [MW]": pyo.value(m.p_ch[t]),
                "Discharge [MW]": pyo.value(m.p_dis[t]),
                "DA power [MW]": pyo.value(m.p_DA[t]),
                "Start energy [MWh]": pyo.value(m.e[t]),
                "End energy [MWh]": pyo.value(m.e[t + 1]),
            }
        )

    results = pd.DataFrame(rows)

    print(f"\nOperating profit: {pyo.value(m.Profit):.2f} EUR")
    print(results.round(3).to_string(index=False))



# PLOT RESULTS

def plot_results(m: pyo.ConcreteModel, batt: BatteryParams):
    delta_h = pyo.value(m.delta_h)
    T = len(m.T)

    # Period boundaries, including the end of the last period.
    hours = [t * delta_h for t in range(T + 1)]

    prices = [pyo.value(m.lambda_DA[t]) for t in m.T]
    charging = [pyo.value(m.p_ch[t]) for t in m.T]
    discharging = [pyo.value(m.p_dis[t]) for t in m.T]
    energy = [pyo.value(m.e[t]) for t in m.E]

    fig, axes = plt.subplots(
        3, 1,
        figsize=(10, 8),
        sharex=True,
        constrained_layout=True,
    )

    # 1. Day-ahead prices
    axes[0].stairs(
        prices, hours,
        color="black",
        linewidth=1.5,
    )
    axes[0].set_ylabel("DA price [EUR/MWh]")
    axes[0].set_title("Day-ahead prices")

    # 2. Charging and discharging power
    # Charging is displayed below zero, matching the DA sign convention.
    axes[1].stairs(
        [-p for p in charging], hours,
        fill=True,
        color="tab:blue",
        alpha=0.7,
        label="Charging",
    )
    axes[1].stairs(
        discharging, hours,
        fill=True,
        color="tab:orange",
        alpha=0.7,
        label="Discharging",
    )
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_ylabel("Power [MW]")
    axes[1].set_title("Battery charging and discharging")
    axes[1].legend(loc="upper right")

    # 3. Stored energy at all period boundaries
    axes[2].plot(
        hours, energy,
        color="tab:green",
        linewidth=2,
        label="Stored energy",
    )
    axes[2].axhline(
        batt.E_min,
        color="grey",
        linestyle="--",
        label="Energy limits",
    )
    axes[2].axhline(
        batt.E_max,
        color="grey",
        linestyle="--",
    )
    axes[2].set_ylabel("Stored energy [MWh]")
    axes[2].set_xlabel("Time from start [h]")
    axes[2].set_title("Battery stored energy")
    axes[2].legend(loc="upper right")

    for ax in axes:
        ax.grid(True, alpha=0.25)
        ax.set_xlim(0, hours[-1])

    fig.suptitle(
        f"Battery DA operation — profit: {pyo.value(m.Profit):.2f} EUR",
        fontsize=13,
    )

    # Save the figure in a results folder next to the script.
    output_dir = Path(__file__).resolve().parent / "results"
    output_dir.mkdir(exist_ok=True)

    fig.savefig(output_dir / "battery_da_operation.png", dpi=300)
    fig.savefig(output_dir / "battery_da_operation.pdf")

    plt.show()



# RUN MODEL

if __name__ == "__main__":
    batt = BatteryParams()

    # Read prices from the Excel file next to this script.
    file_path = Path(__file__).resolve().parent / "DA_01012026.xlsx"
    prices = load_da_prices(file_path)

    model = build_da_model(
        prices=prices,
        batt=batt,
        delta_h=0.25,
    )

    solve_model(model)
    print_results(model)
    plot_results(model, batt)

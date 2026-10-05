from dataclasses import dataclass

import pandas as pd
import pyomo.environ as pyo


# --------------------------------------------------
# BATTERY PARAMETERS
# --------------------------------------------------
@dataclass
class BatteryParams:
    # Power limits [MW]
    P_ch_max: float = 10.0
    P_dis_max: float = 10.0

    # Energy limits and initial energy [MWh]
    E_min: float = 0.0
    E_max: float = 50.0
    e_init: float = 30.0

    # Efficiencies [-]
    eta_ch: float = 0.98
    eta_dis: float = 0.98

    # Costs [EUR/MWh]
    # Start with zero costs to test pure arbitrage.
    grid_tariff: float = 0.0
    degr_cost_per_mwh: float = 0.0


# --------------------------------------------------
# BUILD MODEL
# --------------------------------------------------
def build_da_model(
    prices: list[float],
    batt: BatteryParams,
    delta_h: float = 0.25,
) -> pyo.ConcreteModel:

    T = len(prices)

    # Basic checks on input data
    if T == 0:
        raise ValueError("The price series must contain at least one period.")
    if delta_h <= 0:
        raise ValueError("Period duration must be positive.")
    if not 0 < batt.eta_ch <= 1 or not 0 < batt.eta_dis <= 1:
        raise ValueError("Efficiencies must be in (0, 1].")
    if not batt.E_min <= batt.e_init <= batt.E_max:
        raise ValueError("Initial energy must be within the energy limits.")
    if batt.P_ch_max <= 0 or batt.P_dis_max <= 0:
        raise ValueError("Power limits must be positive.")

    m = pyo.ConcreteModel("BATTERY_DA")


    # Sets
    m.T = pyo.RangeSet(0, T - 1)
    m.E = pyo.RangeSet(0, T)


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
    m.u = pyo.Var(m.T, domain=pyo.Binary)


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

    # Eq. (5): Charging limit.
    def charging_rule(m, t):
        return m.p_ch[t] <= batt.P_ch_max * (1 - m.u[t])

    m.NoSimCh = pyo.Constraint(m.T, rule=charging_rule)

    # Eq. (6): Discharging limit.
    def discharging_rule(m, t):
        return m.p_dis[t] <= batt.P_dis_max * m.u[t]

    m.NoSimDis = pyo.Constraint(m.T, rule=discharging_rule)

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


# --------------------------------------------------
# SOLVE MODEL
# --------------------------------------------------
def solve_model(m: pyo.ConcreteModel):
    # Solve using Gurobi's Python interface.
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


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------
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


# --------------------------------------------------
# RUN MODEL
# --------------------------------------------------
if __name__ == "__main__":
    batt = BatteryParams()

    # Synthetic test prices: 96 quarter-hours = one day.
    # Six hours at each price level.
    prices = (
        [20.0] * 24
        + [50.0] * 24
        + [100.0] * 24
        + [40.0] * 24
    )

    model = build_da_model(
        prices=prices,
        batt=batt,
        delta_h=0.25,
    )

    solve_model(model)
    print_results(model)
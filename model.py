import pyomo.environ as pyo

from input_data import BatteryParams, CaseSettings


def build_model(da_prices: list[float], batt: BatteryParams, case: CaseSettings, fcr_prices: list[float]) -> pyo.ConcreteModel:

    T = len(da_prices)

    m = pyo.ConcreteModel(case.case_name)

    #Sets
    m.T = pyo.RangeSet(0, T - 1)
    m.E = pyo.RangeSet(0, T)
    m.H = pyo.RangeSet(0, T // 4 - 1)       # Hourly FCR-N delivery periods


    #Parameters
    m.delta_h = pyo.Param(initialize=case.delta_h)
    m.delta_fcr = pyo.Param(initialize=1.0)
    m.lambda_DA = pyo.Param(m.T, initialize=dict(enumerate(da_prices)), within=pyo.Reals)
    m.lambda_FCR = pyo.Param(m.H, initialize=dict(enumerate(fcr_prices)),within=pyo.Reals)
    m.grid_tariff = pyo.Param(initialize=batt.grid_tariff if case.include_grid_tariff else 0)
    m.degr_cost = pyo.Param(initialize=batt.degr_cost_per_mwh if case.include_degradation else 0)

    m.fcr_power_factor = pyo.Param(initialize=1.34)         # Power reserved in each direction per MW of FCR-N capacity
    m.fcr_energy_hours = pyo.Param(initialize=1.0)          # Required full-delivery duration in each direction [h]
    m.fcr_min_bid = pyo.Param(initialize=0.1)               # Minimum capacity offered when participating [MW]
    m.fcr_max_bid = pyo.Param(initialize=((batt.P_ch_max + batt.P_dis_max) / (2 * pyo.value(m.fcr_power_factor))))             # Power-based upper bound used to link capacity to participation [MW]


    #Decision variables
    m.p_DA = pyo.Var(m.T, domain=pyo.Reals)
    m.p_ch = pyo.Var(m.T, domain=pyo.NonNegativeReals)
    m.p_dis = pyo.Var(m.T, domain=pyo.NonNegativeReals)
    m.e = pyo.Var(m.E, domain=pyo.Reals)

    m.r_FCR = pyo.Var(m.H, domain=pyo.NonNegativeReals)     # Symmetric FCR-N capacity offered in each hour [MW]
    m.y_FCR = pyo.Var(m.H, domain=pyo.Binary)               # 1: participate in FCR-N, 0: do not participate


    # Disable FCR-N participation when not included
    if not case.include_fcr_n:
        for h in m.H:
            m.r_FCR[h].fix(0)
            m.y_FCR[h].fix(0)

    # Disable DA trading when not included
    if not case.include_da:
        for t in m.T:
            m.p_DA[t].fix(0)
            m.p_ch[t].fix(0)
            m.p_dis[t].fix(0)


    # CONSTRAINTS

    # DA schedule equals net battery power
    def power_link_rule(m, t):
        return m.p_DA[t] == m.p_dis[t] - m.p_ch[t]

    m.PowerLink = pyo.Constraint(m.T, rule=power_link_rule)


    # Battery energy balance
    def energy_balance_rule(m, t):
        return (
            m.e[t + 1]
            == m.e[t]
            + batt.eta_ch * m.p_ch[t] * m.delta_h
            - m.p_dis[t] * m.delta_h / batt.eta_dis
        )

    m.SOC = pyo.Constraint(m.T, rule=energy_balance_rule)


    # Stored energy limits at all time points
    def energy_limits_rule(m, k):
        return pyo.inequality(batt.E_min, m.e[k], batt.E_max)

    m.EnergyLimits = pyo.Constraint(m.E, rule=energy_limits_rule)


    # Power limits
    def charging_limit_rule(m, t):
        return m.p_ch[t] <= batt.P_ch_max

    def discharging_limit_rule(m, t):
        return m.p_dis[t] <= batt.P_dis_max

    m.ChargingLimit = pyo.Constraint(m.T, rule=charging_limit_rule)
    m.DischargingLimit = pyo.Constraint(m.T, rule=discharging_limit_rule)


    # Optional: prevent simultaneous charging and discharging
    if case.prevent_simultaneous:
        m.u = pyo.Var(m.T, domain=pyo.Binary)

        def no_sim_charging_rule(m, t):
            return m.p_ch[t] <= batt.P_ch_max * (1 - m.u[t])

        def no_sim_discharging_rule(m, t):
            return m.p_dis[t] <= batt.P_dis_max * m.u[t]

        m.NoSimCh = pyo.Constraint(m.T, rule=no_sim_charging_rule)
        m.NoSimDis = pyo.Constraint(m.T, rule=no_sim_discharging_rule)


    # Initial and terminal energy
    m.InitSOC = pyo.Constraint(expr=m.e[0] == batt.e_init)
    m.TerminalSOC = pyo.Constraint(expr=m.e[T] == batt.e_init)


    # ------------------------------------------
    # FCR-N CONSTRAINTS

    # Reserve power for upward regulation
    def fcr_up_power_rule(m, t):
        h = t // 4
        required = m.fcr_power_factor * m.r_FCR[h]
        available = batt.P_dis_max - m.p_DA[t]

        return required <= available

    # Reserve power for downward regulation
    def fcr_down_power_rule(m, t):
        h = t // 4
        required = m.fcr_power_factor * m.r_FCR[h]
        available = m.p_DA[t] + batt.P_ch_max

        return required <= available

    m.FCRUpPower = pyo.Constraint(m.T, rule=fcr_up_power_rule)
    m.FCRDownPower = pyo.Constraint(m.T, rule=fcr_down_power_rule)


    # Reserve energy for upward regulation
    def fcr_up_energy_rule(m, t, offset):
        h = t // 4
        k = t + offset  # 0: period start, 1: period end

        required = m.r_FCR[h] * m.fcr_energy_hours / batt.eta_dis
        available = m.e[k] - batt.E_min

        return required <= available

    # Reserve storage space for downward regulation
    def fcr_down_energy_rule(m, t, offset):
        h = t // 4
        k = t + offset  # 0: period start, 1: period end

        required = batt.eta_ch * m.r_FCR[h] * m.fcr_energy_hours
        available = batt.E_max - m.e[k]

        return required <= available

    m.FCRUpEnergy = pyo.Constraint(m.T, [0, 1], rule=fcr_up_energy_rule)
    m.FCRDownEnergy = pyo.Constraint(m.T, [0, 1], rule=fcr_down_energy_rule)


    # Minimum capacity when participating
    def fcr_minimum_bid_rule(m, h):
        return m.r_FCR[h] >= m.fcr_min_bid * m.y_FCR[h]

    # Zero capacity when not participating
    def fcr_participation_rule(m, h):
        return m.r_FCR[h] <= m.fcr_max_bid * m.y_FCR[h]

    m.FCRMinimumBid = pyo.Constraint(m.H, rule=fcr_minimum_bid_rule)
    m.FCRParticipation = pyo.Constraint(m.H, rule=fcr_participation_rule)

    # ------------------------------------------


    # REVENUE AND COSTS

    m.DARevenue = pyo.Expression(
        expr=sum(
            m.lambda_DA[t] * m.p_DA[t] * m.delta_h
            for t in m.T
        )
    )

    # Grid tariff applies only to charging energy drawn from the grid.
    m.GridCost = pyo.Expression(
        expr=sum(
            m.grid_tariff * m.p_ch[t] * m.delta_h
            for t in m.T
        )
    )

    # Degradation cost applies to both charging and discharging throughput
    m.DegradationCost = pyo.Expression(
        expr=sum(
            m.degr_cost * (m.p_ch[t] + m.p_dis[t]) * m.delta_h
            for t in m.T
        )
    )

    # One capacity payment per delivery hour
    m.FCRRevenue = pyo.Expression(
        expr=sum(
            m.lambda_FCR[h] * m.r_FCR[h] * m.delta_fcr
            for h in m.H
        )
    )


    # OBJECTIVE

    m.Profit = pyo.Expression(
        expr=m.DARevenue + m.FCRRevenue- m.GridCost - m.DegradationCost
    )

    m.Obj = pyo.Objective(
        expr=m.Profit,
        sense=pyo.maximize,
    )

    return m




def solve_model(m, solver_name="gurobi_direct", tee=False):
    """Solve the model and check that the solution is optimal."""
    solver = pyo.SolverFactory(solver_name)
    result = solver.solve(m, tee=tee, load_solutions=False)

    if result.solver.termination_condition != pyo.TerminationCondition.optimal:
        raise RuntimeError(
            f"Model not solved to optimality: "
            f"{result.solver.termination_condition}"
        )

    m.solutions.load_from(result)

    return result


# Dual values are calculated while keeping the binary decisions fixed.
def solve_dual_model(m, solver_name="gurobi_direct", tee=False):
    """Calculate dual values by fixing integer variables at their optimal values."""
    lp = m.clone()

    # Fix integer variables at the original optimal solution
    for var in lp.component_data_objects(pyo.Var, active=True):
        if var.is_binary() or var.is_integer():
            if not var.fixed:
                var.fix(round(pyo.value(var)))

            # Make the variable continuous, while keeping it fixed
            var.domain = pyo.Reals

    # Ask the solver to return constraint dual values
    lp.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)

    solve_model(lp, solver_name=solver_name, tee=tee)

    return lp
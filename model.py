import pyomo.environ as pyo

from input_data import BatteryParams, CaseSettings, GridParameters



def build_hydro_model(da_prices, hydro, inflow, delta_h):
    """Build a hydropower model for day-ahead optimisation."""

    T = len(da_prices)

    m = pyo.ConcreteModel("Hydro_DA")

    # SETS
    m.T = pyo.RangeSet(0, T - 1)
    m.E = pyo.RangeSet(0, T)

    # DECISION VARIABLES
    m.p_hydro = pyo.Var(m.T, domain=pyo.NonNegativeReals, bounds=(0, hydro.P_hydro_max))
    m.v = pyo.Var(m.E, domain=pyo.NonNegativeReals, bounds=(0, hydro.V_max))
    m.spill = pyo.Var(m.T, domain=pyo.NonNegativeReals)


    # CONSTRAINTS

    # Reservoir balance
    def reservoir_balance_rule(m, t):
        # 3.6 converts flow in m³/s and energy equivalent in kWh/m³ to MW
        turbine_flow = m.p_hydro[t] / (
            3.6 * hydro.energy_equivalent
        )

        # 3600 converts hours to seconds; 1e6 converts m³ to million m³
        flow_to_volume = 3600 * delta_h / 1_000_000

        return (
            m.v[t + 1]
            == m.v[t]
            + flow_to_volume * (
                inflow[t] - turbine_flow - m.spill[t]
            )
        )

    m.ReservoirBalance = pyo.Constraint(m.T, rule=reservoir_balance_rule)


    # Initial and minimum terminal reservoir volume
    m.InitReservoir = pyo.Constraint(
        expr=m.v[0] == hydro.V_init
    )

    m.TerminalReservoir = pyo.Constraint(
        expr=m.v[T] >= hydro.V_end_min
    )

    # Keep hydropower production constant within each hour
    def hourly_hydro_rule(m, t):
        if t % 4 == 0:
            return pyo.Constraint.Skip

        return m.p_hydro[t] == m.p_hydro[t - 1]

    m.HourlyHydro = pyo.Constraint(m.T, rule=hourly_hydro_rule)


    # OBJECTIVE

    # Maximise day-ahead revenue from hydropower
    m.Profit = pyo.Objective(
        expr=sum(
            da_prices[t] * m.p_hydro[t] * delta_h
            for t in m.T
        ),
        sense=pyo.maximize,
    )

    return m



def build_model(
    da_prices: list[float],
    batt: BatteryParams,
    case: CaseSettings,
    fcr_prices: list[float],
    fcr_volumes: list[float],
    hydro_schedule: list[float],
    grid: GridParameters,
) -> pyo.ConcreteModel:

    T = len(da_prices)

    if len(hydro_schedule) != T:
        raise ValueError(
            "The hydropower schedule must have one value per DA period."
        )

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
    m.FCRVolume = pyo.Param(m.H, initialize=dict(enumerate(fcr_volumes)), within=pyo.NonNegativeReals)      # Historical FCR-N market volume per hour [MW]
    m.fcr_market_share = pyo.Param(initialize=case.fcr_market_share, within=pyo.UnitInterval)       # Maximum assumed share of the historical market volume

    m.fcr_power_factor = pyo.Param(initialize=1.34)         # Power reserved in each direction per MW of FCR-N capacity
    m.fcr_energy_hours = pyo.Param(initialize=1.0)          # Required full-delivery duration in each direction [h]
    m.fcr_min_bid = pyo.Param(initialize=0.1)               # Minimum capacity offered when participating [MW]
    m.fcr_max_bid = pyo.Param(initialize=((batt.P_ch_max + batt.P_dis_max) / (2 * pyo.value(m.fcr_power_factor))))             # Power-based upper bound used to link capacity to participation [MW]

    # Select hydropower production for this case
    if case.hydro_mode == "fixed":
        selected_hydro = hydro_schedule
    elif case.hydro_mode == "none":
        selected_hydro = [0.0] * T
    else:
        raise ValueError(
            f"Unsupported hydro_mode: {case.hydro_mode!r}"
        )

    m.p_hydro_fixed = pyo.Param(
        m.T,
        initialize=dict(enumerate(selected_hydro)),
        within=pyo.NonNegativeReals,
    )

    # Shared grid connection capacities [MW]
    m.P_export_max = pyo.Param(
        initialize=grid.P_export_max,
        within=pyo.NonNegativeReals,
    )

    m.P_import_max = pyo.Param(
        initialize=grid.P_import_max,
        within=pyo.NonNegativeReals,
    )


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


    # Combined scheduled power at the grid connection [MW]
    m.p_grid = pyo.Expression(
        m.T,
        rule=lambda m, t: m.p_hydro_fixed[t] + m.p_DA[t],
    )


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



    # Limit accepted FCR-N capacity to a share of market volume
    def fcr_market_volume_rule(m, h):
        return (
            m.r_FCR[h]
            <= m.fcr_market_share * m.FCRVolume[h]
        )

    m.FCRMarketVolume = pyo.Constraint(m.H, rule=fcr_market_volume_rule)


    # ------------------------------------------

    # GRID CONSTRAINTS

    # Shared export capacity, including upward reserve margin
    def grid_export_rule(m, t):
        h = t // 4
        reserve_margin = m.fcr_power_factor * m.r_FCR[h]

        return (
            m.p_grid[t] + reserve_margin
            <= m.P_export_max
        )


    # Shared import capacity, including downward reserve margin
    def grid_import_rule(m, t):
        h = t // 4
        reserve_margin = m.fcr_power_factor * m.r_FCR[h]

        return (
            m.p_grid[t] - reserve_margin
            >= -m.P_import_max
        )

    if case.include_grid_limits:
        m.GridExport = pyo.Constraint(
            m.T, rule=grid_export_rule
        )
        m.GridImport = pyo.Constraint(
            m.T, rule=grid_import_rule
        )


     # ------------------------------------------


    # REVENUE AND COSTS

    # Battery revenue from day-ahead market, including both charging and discharging.
    m.DARevenue = pyo.Expression(
        expr=sum(
            m.lambda_DA[t] * m.p_DA[t] * m.delta_h
            for t in m.T
        )
    )

    # DA revenue from the fixed hydropower schedule [EUR]
    m.HydroDARevenue = pyo.Expression(
        expr=sum(
            m.lambda_DA[t] * m.p_hydro_fixed[t] * m.delta_h
            for t in m.T
        )
    )

    # Combined DA revenue from battery and hydropower [EUR]
    m.TotalDARevenue = pyo.Expression(
        expr=m.DARevenue + m.HydroDARevenue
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

    # Battery revenue minus battery costs [EUR]
    m.BatteryProfit = pyo.Expression(
        expr=m.DARevenue
        + m.FCRRevenue
        - m.GridCost
        - m.DegradationCost
    )

    # Combined result from battery and fixed hydropower [EUR]
    m.Profit = pyo.Expression(
        expr=m.BatteryProfit + m.HydroDARevenue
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
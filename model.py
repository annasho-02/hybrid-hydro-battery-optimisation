import pyomo.environ as pyo

from input_data import BatteryParams, CaseSettings, GridParameters


def add_hydro_components(m, hydro, inflow, delta_h):
    """Add hydropower variables and constraints to an existing model."""

    T = len(m.T)

    if len(inflow) != T:
        raise ValueError(
            "The inflow series must have one value per model period."
        )

    # DECISION VARIABLES
    m.p_hydro = pyo.Var(
        m.T,
        domain=pyo.NonNegativeReals,
        bounds=(0, hydro.P_hydro_max),
    )

    m.v = pyo.Var(
        m.E,
        domain=pyo.NonNegativeReals,
        bounds=(0, hydro.V_max),
    )

    # Spill flow [m³/s]
    m.spill = pyo.Var(
        m.T,
        domain=pyo.NonNegativeReals,
    )

    # RESERVOIR BALANCE
    def reservoir_balance_rule(m, t):
        # Convert production [MW] to turbine flow [m³/s].
        turbine_flow = (
            m.p_hydro[t] / (3.6 * hydro.energy_equivalent)
        )

        # Convert flow [m³/s] to volume [million m³] per period.
        flow_to_volume = 3600 * delta_h / 1_000_000

        return (
            m.v[t + 1]
            == m.v[t]
            + flow_to_volume
            * (inflow[t] - turbine_flow - m.spill[t])
        )

    m.ReservoirBalance = pyo.Constraint(
        m.T,
        rule=reservoir_balance_rule,
    )

    # INITIAL AND MINIMUM TERMINAL VOLUME
    m.InitReservoir = pyo.Constraint(
        expr=m.v[0] == hydro.V_init
    )

    m.TerminalReservoir = pyo.Constraint(
        expr=m.v[T] >= hydro.V_end_min
    )

    # CONSTANT PRODUCTION WITHIN EACH HOUR
    # Assumes 15-minute periods starting on a full hour.
    def hourly_hydro_rule(m, t):
        if t % 4 == 0:
            return pyo.Constraint.Skip

        return m.p_hydro[t] == m.p_hydro[t - 1]

    m.HourlyHydro = pyo.Constraint(
        m.T,
        rule=hourly_hydro_rule,
    )


def build_hydro_model(da_prices, hydro, inflow, delta_h):
    """Build a hydropower model for day-ahead optimisation."""

    T = len(da_prices)

    m = pyo.ConcreteModel("Hydro_DA")

    # SETS
    m.T = pyo.RangeSet(0, T - 1)
    m.E = pyo.RangeSet(0, T)

    # HYDROPOWER VARIABLES AND CONSTRAINTS
    add_hydro_components(
        m,
        hydro,
        inflow,
        delta_h,
    )

    # OBJECTIVE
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
    mfrr: dict[str, list[float]],
    hydro,
    inflow: list[float],
) -> pyo.ConcreteModel:

    """
    Build a multi-market battery optimisation model with optional hydropower.

    Include DA, FCR-N and mFRR EAM participation according to the case settings.
    Hydropower production can be fixed, cooptimised or excluded.

    """

    T = len(da_prices)      # Number of operating periods

    if len(hydro_schedule) != T:
        raise ValueError(
            "The hydropower schedule must have one value per DA period."
        )

    # Create model using the case name
    m = pyo.ConcreteModel(case.case_name)


    # ================================================================
    # SETS
    # ===============================================================

    m.T = pyo.RangeSet(0, T - 1)       # 15-minute operating periods
    m.E = pyo.RangeSet(0, T)           # Period boundaries for energy and reservoir states
    m.H = pyo.RangeSet(0, T // 4 - 1)  # Hourly FCR-N delivery periods

    m.MFRRDirection = pyo.Set(initialize=("up", "down"))  # Upward and downward mFRR activation directions


    # ================================================================
    # PARAMETERS
    # ================================================================

    #General
    m.delta_h = pyo.Param(initialize=case.delta_h)      # Time-step duration [h]

    #Battery
    m.degr_cost = pyo.Param(initialize=batt.degr_cost_per_mwh if case.include_degradation else 0)       # Degradation cost per MWh charged or discharged [EUR/MWh]

    #Grid
    m.grid_tariff = pyo.Param(initialize=grid.grid_tariff if case.include_grid_tariff else 0)           # Energy charge on net grid imports [EUR/MWh]
    m.P_export_max = pyo.Param(initialize=grid.P_export_max, within=pyo.NonNegativeReals)               # Shared grid export capacity [MW]
    m.P_import_max = pyo.Param(initialize=grid.P_import_max, within=pyo.NonNegativeReals)               # Shared grid import capacity [MW]

    #Day-ahead
    m.lambda_DA = pyo.Param(m.T, initialize=dict(enumerate(da_prices)), within=pyo.Reals)               # DA electricity price [EUR/MWh]

    #FCR-N
    m.delta_fcr = pyo.Param(initialize=1.0)         # Delivery period duration [h]
    m.lambda_FCR = pyo.Param(m.H, initialize=dict(enumerate(fcr_prices)),within=pyo.Reals)                  # FCR-N capacityprice [EUR/MWh]
    m.FCRVolume = pyo.Param(m.H, initialize=dict(enumerate(fcr_volumes)), within=pyo.NonNegativeReals)      # Historical FCR-N market volume per hour [MW]
    m.fcr_market_share = pyo.Param(initialize=case.fcr_market_share, within=pyo.UnitInterval)               # Maximum assumed share of the historical market volume
    m.fcr_power_factor = pyo.Param(initialize=1.34)                                                         # Power reserved in each direction per MW of FCR-N capacity
    m.fcr_energy_hours = pyo.Param(initialize=1.0)                                                          # Required full-delivery duration in each direction [h]
    m.fcr_min_bid = pyo.Param(initialize=0.1)                                                               # Minimum capacity offered when participating [MW]
    m.fcr_max_bid = pyo.Param(initialize=((batt.P_ch_max + batt.P_dis_max) / (2 * pyo.value(m.fcr_power_factor))))      # Power-based upper bound on FCR-N capacity [MW]

    #mFRR EAM
    m.mfrr_market_share = pyo.Param(initialize=case.mfrr_market_share, within=pyo.UnitInterval)             # Maximum assumed share of historical activation volume
    m.mfrr_min_bid = pyo.Param(initialize=1.0)                                  # Minimum activated power when participating [MW]
    
    m.lambda_MFRR = pyo.Param(          # Activation price in each direction [EUR/MWh]
        m.T, m.MFRRDirection,
        initialize=lambda m, t, d: mfrr[f"price_{d}"][t],
        within=pyo.Reals,
    )
    
    m.MFRRVolume = pyo.Param(           # Historical activation volume in each direction [MW]
        m.T, m.MFRRDirection,
        initialize=lambda m, t, d: mfrr[f"sa_{d}"][t],
        within=pyo.NonNegativeReals,
    )
    
    m.MFRRLimit = pyo.Param(            # Activation upper bound based on market share and battery power [MW]
        m.T, m.MFRRDirection,
        initialize=lambda m, t, d: min(
            pyo.value(m.mfrr_market_share * m.MFRRVolume[t, d]),
            batt.P_ch_max + batt.P_dis_max,
        ),
        within=pyo.NonNegativeReals,
    )


    # ================================================================
    # DECISION VARIABLES
    # ================================================================

    #Battery
    m.p_ch = pyo.Var(m.T, domain=pyo.NonNegativeReals)                      # Charging power [MW]
    m.p_dis = pyo.Var(m.T, domain=pyo.NonNegativeReals)                     # Discharging power [MW]
    m.e = pyo.Var(m.E, domain=pyo.Reals)                                    # Stored energy [MWh]
    if case.prevent_simultaneous:
        m.u = pyo.Var(m.T, domain=pyo.Binary)                               # 1: discharging allowed, 0: charging allowed

    #Grid
    m.p_grid_import = pyo.Var(m.T, domain=pyo.NonNegativeReals)             # Net grid import used to calculate grid cost [MW]

    #Day-ahead
    m.p_DA = pyo.Var(m.T, domain=pyo.Reals)                                 # Battery DA schedule: positive = sale, negative = purchase [MW]
    
    if case.enforce_da_soc:     # Variables for the DA-only schedule
        m.p_ch_DA = pyo.Var(m.T, bounds=(0, batt.P_ch_max))
        m.p_dis_DA = pyo.Var(m.T, bounds=(0, batt.P_dis_max))
        m.u_DA = pyo.Var(m.T, domain=pyo.Binary)
        m.e_DA = pyo.Var(m.E, bounds=(batt.E_min, batt.E_max))

    #FCR-N
    m.r_FCR = pyo.Var(m.H, domain=pyo.NonNegativeReals)                     # Symmetric FCR-N capacity offered in each hour [MW]
    m.y_FCR = pyo.Var(m.H, domain=pyo.Binary)                               # 1: participate in FCR-N, 0: do not participate

    #mFRR EAM
    m.p_MFRR = pyo.Var(m.T, m.MFRRDirection, domain=pyo.NonNegativeReals)   # Activated mFRR power in each direction [MW]
    m.y_MFRR = pyo.Var(m.T, m.MFRRDirection, domain=pyo.Binary)             # 1: participation in this direction, 0: no participation


    # ================================================================
    # HYDROPOWER: VARIABLES, CONSTRAINTS AND CASE SETTINGS
    # ================================================================

    # Kept together because add_hydro_components() adds both variables and constraints.

    # Add hydropower variables and constraints for fixed or cooptimized operation.
    if case.hydro_mode in ("fixed", "cooptimized"):
        add_hydro_components(
            m,
            hydro,
            inflow,
            case.delta_h,
        )

        # Fix production to the input schedule; otherwise optimise it jointly with the battery.
        if case.hydro_mode == "fixed":
            for t in m.T:
                m.p_hydro[t].fix(hydro_schedule[t])

    elif case.hydro_mode == "none":
        # Set hydropower production to zero for battery-only operation.
        m.p_hydro = pyo.Var(
            m.T,
            domain=pyo.NonNegativeReals,
        )

        for t in m.T:
            m.p_hydro[t].fix(0.0)

    else:
        raise ValueError(
            f"Unsupported hydro_mode: {case.hydro_mode!r}"
        )


    # ================================================================
    # VARIABLE FIXING AND CASE SETTINGS
    # ================================================================

    # Disable FCR-N participation when not included
    if not case.include_fcr_n:
        for h in m.H:
            m.r_FCR[h].fix(0)
            m.y_FCR[h].fix(0)

    # Disable DA trading when not included
    if not case.include_da:
        for t in m.T:
            m.p_DA[t].fix(0)

            if not case.include_mfrr_eam:
                m.p_ch[t].fix(0)
                m.p_dis[t].fix(0)

    # Disable mFRR EAM participation when not included.
    if not case.include_mfrr_eam:
        for t, d in m.p_MFRR:
            m.p_MFRR[t, d].fix(0)
            m.y_MFRR[t, d].fix(0)

    # Initial and terminal energy for the optional DA schedule.
    if case.enforce_da_soc:
        m.e_DA[0].fix(batt.e_init)
        m.e_DA[T].fix(batt.e_init)


    # ================================================================
    # OPERATIONAL EXPRESSIONS
    # ================================================================

    #Battery

    # Actual battery power after mFRR activation
    m.p_battery_actual = pyo.Expression(
        m.T,
        rule=lambda m, t: (
            m.p_DA[t] + m.p_MFRR[t, "up"] - m.p_MFRR[t, "down"]
        ),
    )

    #Shared grid connection

    # Actual power at the shared grid connection
    m.p_grid = pyo.Expression(
        m.T,
        rule=lambda m, t: m.p_hydro[t] + m.p_battery_actual[t],
    )


    # ================================================================
    # CONSTRAINTS
    # ================================================================

    # BATTERY CONSTRAINTS

    def power_link_rule(m, t):
        return m.p_dis[t] - m.p_ch[t] == m.p_battery_actual[t]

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

    # DAY-AHEAD SCHEDULE FEASIBILITY CONSTRAINTS

    if case.enforce_da_soc:

        m.DAPowerLink = pyo.Constraint(
            m.T,
            rule=lambda m, t: (
                m.p_DA[t] == m.p_dis_DA[t] - m.p_ch_DA[t]
            ),
        )

        # Allow only charging or discharging in each DA period.
        m.DANoSimCh = pyo.Constraint(
            m.T,
            rule=lambda m, t: (
                m.p_ch_DA[t] <= batt.P_ch_max * (1 - m.u_DA[t])
            ),
        )

        m.DANoSimDis = pyo.Constraint(
            m.T,
            rule=lambda m, t: (
                m.p_dis_DA[t] <= batt.P_dis_max * m.u_DA[t]
            ),
        )

        # Track stored energy when following only the DA schedule.
        def da_energy_balance_rule(m, t):
            return (
                m.e_DA[t + 1]
                == m.e_DA[t]
                + batt.eta_ch * m.p_ch_DA[t] * m.delta_h
                - m.p_dis_DA[t] * m.delta_h / batt.eta_dis
            )

        m.DASOC = pyo.Constraint(m.T, rule=da_energy_balance_rule)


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


    # Keep enough power available for FCR-N during mFRR activation
    if case.include_mfrr_eam:
        m.FCRUpPowerActual = pyo.Constraint(
            m.T,
            rule=lambda m, t: (
                m.fcr_power_factor * m.r_FCR[t // 4]
                <= batt.P_dis_max - m.p_battery_actual[t]
            ),
        )

        m.FCRDownPowerActual = pyo.Constraint(
            m.T,
            rule=lambda m, t: (
                m.fcr_power_factor * m.r_FCR[t // 4]
                <= m.p_battery_actual[t] + batt.P_ch_max
            ),
        )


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


    # Keep enough energy and storage space for FCR-N along the DA schedule
    if case.enforce_da_soc:
        def fcr_up_energy_da_rule(m, t, offset):
            h = t // 4
            k = t + offset

            required = m.r_FCR[h] * m.fcr_energy_hours / batt.eta_dis
            available = m.e_DA[k] - batt.E_min

            return required <= available

        def fcr_down_energy_da_rule(m, t, offset):
            h = t // 4
            k = t + offset

            required = batt.eta_ch * m.r_FCR[h] * m.fcr_energy_hours
            available = batt.E_max - m.e_DA[k]

            return required <= available

        m.FCRUpEnergyDA = pyo.Constraint(
            m.T, [0, 1], rule=fcr_up_energy_da_rule
        )
        m.FCRDownEnergyDA = pyo.Constraint(
            m.T, [0, 1], rule=fcr_down_energy_da_rule
        )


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

    # mFRR EAM CONSTRAINS

    if case.include_mfrr_eam:
        m.MFRRMinimumBid = pyo.Constraint(
            m.T, m.MFRRDirection,
            rule=lambda m, t, d: m.p_MFRR[t, d] >= m.mfrr_min_bid * m.y_MFRR[t, d],
        )
        m.MFRRParticipation = pyo.Constraint(
            m.T, m.MFRRDirection,
            rule=lambda m, t, d: m.p_MFRR[t, d] <= m.MFRRLimit[t, d] * m.y_MFRR[t, d],
        )
        m.MFRROneDirection = pyo.Constraint(
            m.T,
            rule=lambda m, t: m.y_MFRR[t, "up"] + m.y_MFRR[t, "down"] <= 1,
        )


    # ------------------------------------------

    # GRID CONSTRAINTS

    m.GridImportDefinition = pyo.Constraint(
        m.T,
        rule=lambda m, t: (
            m.p_grid_import[t] >= -m.p_grid[t]
        ),
    )

    # Check the export limit with room for FCR-N up
    def grid_export_rule(m, t):
        h = t // 4
        reserve_margin = m.fcr_power_factor * m.r_FCR[h]

        return m.p_grid[t] + reserve_margin <= m.P_export_max

    # Check the import limit with room for FCR-N down
    def grid_import_rule(m, t):
        h = t // 4
        reserve_margin = m.fcr_power_factor * m.r_FCR[h]

        return m.p_grid[t] - reserve_margin >= -m.P_import_max

    # Check the export limit for the DA schedule
    def grid_export_baseline_rule(m, t):
        h = t // 4
        reserve_margin = m.fcr_power_factor * m.r_FCR[h]
        planned_grid_power = m.p_hydro[t] + m.p_DA[t]

        return planned_grid_power + reserve_margin <= m.P_export_max

    # Check the import limit for the DA schedule
    def grid_import_baseline_rule(m, t):
        h = t // 4
        reserve_margin = m.fcr_power_factor * m.r_FCR[h]
        planned_grid_power = m.p_hydro[t] + m.p_DA[t]

        return planned_grid_power - reserve_margin >= -m.P_import_max

    if case.include_grid_limits:
        m.GridExport = pyo.Constraint(m.T, rule=grid_export_rule)
        m.GridImport = pyo.Constraint(m.T, rule=grid_import_rule)

        # With mFRR enabled, check the DA schedule as well
        if case.include_mfrr_eam:
            m.GridExportBaseline = pyo.Constraint(
                m.T, rule=grid_export_baseline_rule
            )
            m.GridImportBaseline = pyo.Constraint(
                m.T, rule=grid_import_baseline_rule
            )


    # ================================================================
    # REVENUE AND COST EXPRESSIONS
    # ================================================================

    # BATTERY MARKET REVENUES

    # Battery revenue from day-ahead market, including both charging and discharging.
    m.DARevenue = pyo.Expression(
        expr=sum(
            m.lambda_DA[t] * m.p_DA[t] * m.delta_h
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

    # Net payment for activated mFRR energy
    m.MFRRRevenue = pyo.Expression(
        expr=sum(
            (
                m.lambda_MFRR[t, "up"] * m.p_MFRR[t, "up"]
                - m.lambda_MFRR[t, "down"] * m.p_MFRR[t, "down"]
            ) * m.delta_h
            for t in m.T
        )
    )


    # HYDROPOWER AND TOTAL DAY-AHEAD REVENUE
    
    # DA revenue from hydropower [EUR]
    m.HydroDARevenue = pyo.Expression(
        expr=sum(
            m.lambda_DA[t] * m.p_hydro[t] * m.delta_h
            for t in m.T
        )
    )

    # Combined DA revenue from battery and hydropower [EUR]
    m.TotalDARevenue = pyo.Expression(
        expr=m.DARevenue + m.HydroDARevenue
    )


    # GRID COST

    # Simplified energy charge on net grid imports.
    m.GridCost = pyo.Expression(
        expr=sum(
            m.grid_tariff * m.p_grid_import[t] * m.delta_h
            for t in m.T
        )
    )


    #BATTERY DEGRADATION COST

    # Degradation cost applies to both charging and discharging throughput
    m.DegradationCost = pyo.Expression(
        expr=sum(
            m.degr_cost * (m.p_ch[t] + m.p_dis[t]) * m.delta_h
            for t in m.T
        )
    )


    # ================================================================
    # PROFIT EXPRESSIONS
    # ================================================================

    # Battery revenue minus battery costs [EUR]
    m.BatteryProfit = pyo.Expression(
        expr=m.DARevenue
        + m.FCRRevenue
        + m.MFRRRevenue
        - m.GridCost
        - m.DegradationCost
    )

    # Combined operating profit from battery and hydropower [EUR]
    m.Profit = pyo.Expression(
        expr=m.BatteryProfit + m.HydroDARevenue
    )


    # ================================================================
    # OBJECTIVE
    # ================================================================

    m.Obj = pyo.Objective(
        expr=m.Profit,
        sense=pyo.maximize,
    )

    return m




def solve_model(m, solver_name="appsi_highs", tee=False):
    """Solve the model and check that the solution is optimal."""
    solver = pyo.SolverFactory(solver_name)
    solver.options["mip_rel_gap"] = 1e-7
    result = solver.solve(m, tee=tee, load_solutions=False)

    if result.solver.termination_condition != pyo.TerminationCondition.optimal:
        raise RuntimeError(
            f"Model not solved to optimality: "
            f"{result.solver.termination_condition}"
        )

    m.solutions.load_from(result)

    return result


# Dual values are calculated while keeping the binary decisions fixed.
def solve_dual_model(m, solver_name="appsi_highs", tee=False):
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





def check_mfrr_activation_bound_dual(
    dual_model,
    t=4,
    direction="up",
    epsilon=0.001,
):
    """
    Check a dual value by changing one constraint bound
    in a copy of the solved fixed-integer LP.

    t=4 corresponds to 01:00--01:15 for a midnight start
    and 15-minute periods.
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be positive.")

    active = pyo.value(
        dual_model.y_MFRR[t, direction]
    )

    if active < 0.5:
        raise ValueError(
            "Choose a period with active mFRR participation."
        )

    constraint = dual_model.MFRRParticipation[
        t, direction
    ]

    base_profit = pyo.value(dual_model.Obj)
    base_bound = pyo.value(constraint.upper)
    dual = dual_model.dual.get(constraint)

    if dual is None:
        raise ValueError(
            "No dual value found for the selected constraint."
        )

    print(
        f"\nDual check: MFRRParticipation"
        f"[{t}, {direction}]"
    )
    print(f"Original bound: {base_bound:.6f} MW")
    print(f"Dual value: {dual:.6f} EUR/MW")

    for change in (-epsilon, epsilon):
        test_model = dual_model.clone()

        test_constraint = test_model.MFRRParticipation[
            t, direction
        ]

        # Change only this constraint bound.
        # Keep all fixed integer decisions unchanged.
        test_constraint.set_value(
            (
                None,
                test_constraint.body,
                base_bound + change,
            )
        )

        solve_model(test_model)

        actual_change = (
            pyo.value(test_model.Obj) - base_profit
        )
        predicted_change = dual * change

        print(f"\nBound change: {change:+.6f} MW")
        print(
            f"Predicted profit change: "
            f"{predicted_change:+.8f} EUR"
        )
        print(
            f"Actual profit change:    "
            f"{actual_change:+.8f} EUR"
        )
        print(
            f"Difference:              "
            f"{actual_change - predicted_change:+.8f} EUR"
        )



def check_export_dual(
    dual_model,
    t=53,
    epsilon=0.001,
):
    """
    Check the actual grid export constraint in one period.

    With 15-minute periods starting at midnight:
    t=53 corresponds to 13:15--13:30.

    Integer decisions remain fixed.
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be positive.")

    constraint = dual_model.GridExport[t]

    if not constraint.has_ub():
        raise ValueError(
            "The selected constraint must have an upper bound."
        )

    dual = dual_model.dual.get(constraint)

    if dual is None:
        raise ValueError(
            "No dual value found for the export constraint."
        )

    base_profit = pyo.value(dual_model.Obj)
    base_upper = pyo.value(constraint.upper)
    base_slack = constraint.uslack()

    print(
        f"\nExport dual check: {dual_model.name}"
        f"\nConstraint: GridExport[{t}]"
        f"\nPeriod: 13:15--13:30"
        f"\nOriginal slack: {base_slack:.8f} MW"
        f"\nDual value: {dual:.6f} EUR/MW"
    )

    for change in (-epsilon, epsilon):
        test_model = dual_model.clone()
        test_constraint = test_model.GridExport[t]

        # Positive change relaxes this period's export limit.
        # Negative change tightens it.
        test_constraint.set_value(
            (
                None,
                test_constraint.body,
                base_upper + change,
            )
        )

        solve_model(test_model)

        actual_change = (
            pyo.value(test_model.Obj) - base_profit
        )
        predicted_change = dual * change

        print(
            f"\nExport-bound change: {change:+.6f} MW"
            f"\nPredicted profit change: "
            f"{predicted_change:+.8f} EUR"
            f"\nActual profit change:    "
            f"{actual_change:+.8f} EUR"
            f"\nDifference:              "
            f"{actual_change - predicted_change:+.8f} EUR"
        )

        print(
            "Operating response:"
            f"\n  Hydropower: "
            f"{pyo.value(dual_model.p_hydro[t]):.6f}"
            f" -> {pyo.value(test_model.p_hydro[t]):.6f} MW"
            f"\n  Actual battery power: "
            f"{pyo.value(dual_model.p_battery_actual[t]):.6f}"
            f" -> "
            f"{pyo.value(test_model.p_battery_actual[t]):.6f} MW"
            f"\n  FCR-N reservation: "
            f"{pyo.value(dual_model.r_FCR[t // 4]):.6f}"
            f" -> "
            f"{pyo.value(test_model.r_FCR[t // 4]):.6f} MW"
        )



from pyomo.environ import *
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def run_dro_mpc(
        pv_profiles,
        pv_times,
        start_time,
        p_pv_max,
        E_max,
        p_bat_max,
        load_profile,
        current_soc,
        scenario_weights,
        epsilon,
        grid_penalty=None,
        horizon=24,
        dt=0.25,
        eta_ch=0.95,
        eta_dis=0.95,
        soc_min=0.35,
        soc_max=1.0,
        grid_limit=0.01,
        lambda_grid=0.001,
        lambda_battery=5

):
    # =====================================================
    # TIME SETTINGS
    # =====================================================
    start_time = pd.to_datetime(start_time)

    if grid_penalty is None:
        grid_penalty = np.zeros(horizon)

    valid_profiles = np.array(pv_profiles)

    # =====================================================
    # BUILD MODEL
    # =====================================================
    model = ConcreteModel()

    # =====================================================
    # SETS
    # =====================================================
    model.S = RangeSet(0, len(valid_profiles) - 1)
    model.T = RangeSet(0, horizon - 1)

    # =====================================================
    # PARAMETERS
    # =====================================================
    pv_dict = {}
    for s in range(len(valid_profiles)):
        for t in range(horizon):
            pv_dict[s, t] = float(valid_profiles[s][t]) * p_pv_max

    model.pv = Param(model.S, model.T, initialize=pv_dict)

    demand_dict = {t: float(load_profile[t]) for t in range(horizon)}

    model.p_load = Param(model.T, initialize=demand_dict)

    # =====================================================
    # DECISION VARIABLES
    # =====================================================
    model.p_ch = Var(model.T, bounds=(0, p_bat_max))
    model.p_dis = Var(model.T, bounds=(0, p_bat_max))
    model.soc = Var(model.T, bounds=(soc_min, soc_max))

    model.p_grid_import = Var(model.S, model.T, bounds=(0, grid_limit))
    model.p_grid_export = Var(model.S, model.T, bounds=(0, grid_limit))
    # when solar is not avaible slack bus to take some extra
    model.pv_slack = Var(model.S, model.T, bounds=(0, 0.01))  # max 0.05 MW

    model.sc_cost = Var(model.S)
    model.soc_violation = Var(model.T, bounds=(-0.1, 0.35))
    model.z_worst = Var()

    # =====================================================
    # OBJECTIVE & COST SCENARIO (PENALTY BASED CONTROL)
    # =====================================================
    def scenario_cost_rule(m, s):
        return m.sc_cost[s] == sum(
            # grid tracking
            10000.0 * (m.p_grid_import[s, t] ** 2)
            + 10.0 * (m.p_grid_export[s, t] ** 2)
            # charging and discharging ( -ve sign is reward and +ve sign is penalty

            # Battery degradation (Keep it quadratic)
            + lambda_battery * (m.p_ch[t] ** 2 + m.p_dis[t] ** 2)

            # slack terms
            + lambda_grid * grid_penalty[t]
            + 5000.0 * m.soc_violation[t] ** 2
            + 10000.0 * m.pv_slack[s, t] ** 2  # penalty for over usign pv slack
            for t in m.T
        )

    model.sc_cost_constraint = Constraint(model.S, rule=scenario_cost_rule)

    # Best-case optimization setup

    def worst_case_rule(m, s):
        return m.z_worst >= m.sc_cost[s]

    model.worst_case_constraint = Constraint(
        model.S,
        rule=worst_case_rule
    )

    mean_cost = sum(
        scenario_weights[s] * model.sc_cost[s]
        for s in model.S
    )

    model.obj = Objective(

        expr=
        mean_cost
        + epsilon * model.z_worst,

        sense=minimize
    )

    # =====================================================
    # POWER BALANCE
    # =====================================================
    def power_balance_rule(m, s, t):
        return (
                m.pv[s, t]
                + m.p_dis[t]
                - m.p_ch[t]
                + m.p_grid_import[s, t]
                - m.p_grid_export[s, t]
                == model.p_load[t]
        )

    model.balance = Constraint(model.S, model.T, rule=power_balance_rule)

    # =====================================================
    # SOC FLOOR VIOLATION TRACKING (CONTINUOUS CONTROLS)
    # =====================================================
    def soc_violation_rule(m, t):
        # Smooth mathematical equivalent of: soc_violation = max(0, 0.5 - soc)
        return m.soc_violation[t] >= 0.5 - m.soc[t]

    model.soc_violation_cons = Constraint(model.T, rule=soc_violation_rule)

    # =====================================================
    # SOC DYNAMICS
    # =====================================================
    def soc_rule(m, t):
        if t == 0:
            return (
                    m.soc[t] == current_soc
                    + (dt * eta_ch * m.p_ch[t] / E_max)
                    - (dt * m.p_dis[t] / (eta_dis * E_max))
            )
        return (
                m.soc[t] == m.soc[t - 1]
                + (dt * eta_ch * m.p_ch[t] / E_max)
                - (dt * m.p_dis[t] / (eta_dis * E_max))
        )

    model.soc_constraint = Constraint(model.T, rule=soc_rule)

    # =====================================================
    # SOLVER
    # =====================================================
    solver = SolverFactory(
        'ipopt',
        executable=r"C:\Users\LF15NS\OneDrive - Aalborg Universitet\Skrivebord\BRD\TARise\AIT\Ipopt-3.14.19-win64-msvs2022-md\Ipopt-3.14.19-win64-msvs2022-md\bin\ipopt.exe"
    )
    solver.solve(model)

    # =====================================================
    # EXTRACT RESULTS
    # =====================================================
    p_ch = np.array([value(model.p_ch[t]) for t in model.T])
    p_dis = np.array([value(model.p_dis[t]) for t in model.T])

    battery = p_dis - p_ch

    soc = np.array([value(model.soc[t]) for t in model.T])

    grid_import = np.array([
        np.mean([value(model.p_grid_import[s, t]) for s in model.S])
        for t in model.T
    ])
    grid_export = np.array([
        np.mean([value(model.p_grid_export[s, t]) for s in model.S])
        for t in model.T
    ])

    # Find scenario costs
    scenario_costs = np.array([
        value(model.sc_cost[s])
        for s in model.S
    ])

    # Active scenario for current formulation
    active_s = np.argmin(scenario_costs)

    # PV profile that drove the battery decision
    pv_used = np.array([
        value(model.pv[active_s, t])
        for t in model.T
    ])

    # Demand profile used
    demand_used = np.array([
        value(model.p_load[t])
        for t in model.T
    ])

    grid_import1 = np.array([
        value(model.p_grid_import[active_s, t])
        for t in model.T
    ])
    grid_export1 = np.array([
        value(model.p_grid_export[active_s, t])
        for t in model.T
    ])

    return {
        "battery": battery,
        "soc": soc,
        "p_charge": p_ch,
        "p_discharge": p_dis,
        "grid_import": grid_import,
        "grid_export": grid_export,
        "pv_forecast": np.max(valid_profiles, axis=0) * p_pv_max
    }


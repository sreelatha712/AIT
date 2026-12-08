
from pyomo.environ import *
import pandas as pd
import numpy as np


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
    # SOLVER SETUP
    # =====================================================
    # IPOPT is expected to be installed inside Docker/Linux
    print("[Optimizer] Using IPOPT from system PATH")

    solver = SolverFactory("ipopt")

    if not solver.available():
        raise RuntimeError(
            "IPOPT solver is not available. "
            "Please install IPOPT in the Docker image."
        )


    # =====================================================
    # TIME AND INPUT DATA
    # =====================================================

    start_time = pd.to_datetime(start_time)

    if grid_penalty is None:
        grid_penalty = np.zeros(horizon)

    valid_profiles = np.array(pv_profiles)


    # =====================================================
    # BUILD PYOMO MODEL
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
            pv_dict[s, t] = (
                float(valid_profiles[s][t])
                * p_pv_max
            )


    model.pv = Param(
        model.S,
        model.T,
        initialize=pv_dict
    )


    demand_dict = {
        t: float(load_profile[t])
        for t in range(horizon)
    }


    model.p_load = Param(
        model.T,
        initialize=demand_dict
    )


    # =====================================================
    # DECISION VARIABLES
    # =====================================================

    # Battery charging power
    model.p_ch = Var(
        model.T,
        bounds=(0, p_bat_max)
    )


    # Battery discharge power
    model.p_dis = Var(
        model.T,
        bounds=(0, p_bat_max)
    )


    # State of charge
    model.soc = Var(
        model.T,
        bounds=(soc_min, soc_max)
    )


    # Grid import/export per scenario
    model.p_grid_import = Var(
        model.S,
        model.T,
        bounds=(0, grid_limit)
    )


    model.p_grid_export = Var(
        model.S,
        model.T,
        bounds=(0, grid_limit)
    )


    # PV slack variable
    model.pv_slack = Var(
        model.S,
        model.T,
        bounds=(0, 0.01)
    )


    # Scenario costs
    model.sc_cost = Var(model.S)


    # SOC violation tracking
    model.soc_violation = Var(
        model.T,
        bounds=(-0.1, 0.35)
    )


    # Worst-case cost variable
    model.z_worst = Var()
    # =====================================================
    # OBJECTIVE & SCENARIO COST
    # =====================================================

    def scenario_cost_rule(m, s):

        return m.sc_cost[s] == sum(

            # Grid import penalty
            10000.0 * (m.p_grid_import[s, t] ** 2)

            # Grid export penalty
            + 10.0 * (m.p_grid_export[s, t] ** 2)

            # Battery degradation penalty
            + lambda_battery * (
                m.p_ch[t] ** 2
                +
                m.p_dis[t] ** 2
            )

            # External grid penalty
            + lambda_grid * grid_penalty[t]

            # SOC violation penalty
            + 5000.0 * m.soc_violation[t] ** 2

            # PV slack penalty
            + 10000.0 * m.pv_slack[s, t] ** 2

            for t in m.T

        )


    model.sc_cost_constraint = Constraint(
        model.S,
        rule=scenario_cost_rule
    )


    # =====================================================
    # WORST CASE COST CONSTRAINT
    # =====================================================

    def worst_case_rule(m, s):

        return m.z_worst >= m.sc_cost[s]


    model.worst_case_constraint = Constraint(
        model.S,
        rule=worst_case_rule
    )


    # =====================================================
    # DRO OBJECTIVE
    # =====================================================

    mean_cost = sum(
        scenario_weights[s] * model.sc_cost[s]
        for s in model.S
    )


    model.obj = Objective(
        expr=
            mean_cost
            +
            epsilon * model.z_worst,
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

            ==

            m.p_load[t]

        )


    model.balance = Constraint(
        model.S,
        model.T,
        rule=power_balance_rule
    )


    # =====================================================
    # SOC VIOLATION TRACKING
    # =====================================================

    def soc_violation_rule(m, t):

        return (
            m.soc_violation[t]
            >=
            0.5 - m.soc[t]
        )


    model.soc_violation_cons = Constraint(
        model.T,
        rule=soc_violation_rule
    )


    # =====================================================
    # SOC DYNAMICS
    # =====================================================

    def soc_rule(m, t):

        if t == 0:

            return (

                m.soc[t]

                ==

                current_soc

                +

                (
                    dt
                    *
                    eta_ch
                    *
                    m.p_ch[t]
                    /
                    E_max
                )

                -

                (
                    dt
                    *
                    m.p_dis[t]
                    /
                    (eta_dis * E_max)
                )

            )


        return (

            m.soc[t]

            ==

            m.soc[t-1]

            +

            (
                dt
                *
                eta_ch
                *
                m.p_ch[t]
                /
                E_max
            )

            -

            (
                dt
                *
                m.p_dis[t]
                /
                (eta_dis * E_max)
            )

        )


    model.soc_constraint = Constraint(
        model.T,
        rule=soc_rule
    )


    # =====================================================
    # SOLVE OPTIMIZATION
    # =====================================================

    print("[Optimizer] Solving DRO-MPC problem...")

    results = solver.solve(
        model,
        tee=False
    )


    if results.solver.termination_condition != TerminationCondition.optimal:

        raise RuntimeError(
            "Optimization failed: "
            + str(results.solver.termination_condition)
        )


    # =====================================================
    # EXTRACT RESULTS
    # =====================================================

    p_ch = np.array(
        [
            value(model.p_ch[t])
            for t in model.T
        ]
    )


    p_dis = np.array(
        [
            value(model.p_dis[t])
            for t in model.T
        ]
    )


    battery = p_dis - p_ch


    soc = np.array(
        [
            value(model.soc[t])
            for t in model.T
        ]
    )


    grid_import = np.array(

        [

            np.mean(
                [
                    value(model.p_grid_import[s, t])
                    for s in model.S
                ]
            )

            for t in model.T

        ]

    )


    grid_export = np.array(

        [

            np.mean(
                [
                    value(model.p_grid_export[s, t])
                    for s in model.S
                ]
            )

            for t in model.T

        ]

    )


    scenario_costs = np.array(

        [
            value(model.sc_cost[s])
            for s in model.S
        ]

    )


    active_s = np.argmin(
        scenario_costs
    )


    return {

        "battery": battery,

        "soc": soc,

        "p_charge": p_ch,

        "p_discharge": p_dis,

        "grid_import": grid_import,

        "grid_export": grid_export,

        "pv_forecast":
            np.max(
                valid_profiles,
                axis=0
            )
            *
            p_pv_max

    }
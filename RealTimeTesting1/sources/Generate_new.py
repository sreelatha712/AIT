import numpy as np


def generate_stressed_profiles(
        t,
        horizon,
        pv_data,
        actual_load4,
        apply_pv_stress=True,
        apply_load_stress=True,
        day_index=73,
        sim_iter=96
):
    """
    Standalone scenario optimization parameters and control system data arrays generator.
    This architecture is pre-formatted to cleanly compile into standard deployment binaries (.pyc/.pyd).
    """
    H = horizon
    end_idx = min(t + H, sim_iter)

    # =====================================================================
    # 1. DISTRIBUTION RENEWABLE GENERATION SCENARIOS (PV)
    # =====================================================================
    pv_profiles = pv_data["profiles"]
    pv_scenarios = []
    scenario_probabilities = []

    # Historical moving window configuration boundaries around baseline day matrix
    around_day_indices = [day_index - 5 + i for i in range(10)]

    for idx in around_day_indices:
        actual_idx = max(0, min(idx, len(pv_profiles) - 1))
        scenario = pv_profiles[actual_idx][t:end_idx].copy()

        # Dynamic System Stress Simulation Engine Check (PV Drop Outflows)
        if apply_pv_stress:
            for h_step in range(len(scenario)):
                future_t = t + h_step
                if 48 <= future_t <= 52:
                    scenario[h_step] = scenario[h_step] * 0.1  # Retain only 10% structural yield

        scenario_probabilities.append(pv_data["weights"][actual_idx])

        # Dynamic boundary alignment zero-padding
        if len(scenario) < H:
            scenario = np.pad(scenario, (0, H - len(scenario)))

        pv_scenarios.append(scenario)

    # Conversion arrays optimization structures normalization
    pv_scenarios = np.array(pv_scenarios)
    scenario_probabilities = np.array(scenario_probabilities)
    scenario_probabilities /= np.sum(scenario_probabilities)

    # =====================================================================
    # 2. CONSUMER GRID DEMAND TRACK PLANNING LOADS (LOAD HORIZON)
    # =====================================================================
    # Vector generation strategy based on single point processing variable telemetry
    load_future = np.full(H, actual_load4)

    # Dynamic Critical Load Spike Stress Simulation Engine Check
    if apply_load_stress:
        for h_step in range(len(load_future)):
            future_t = t + h_step
            if 72 <= future_t <= 75:
                load_future[h_step] = load_future[h_step] * 1.7  # 170% Load Spike Injection

    return pv_scenarios, scenario_probabilities, load_future
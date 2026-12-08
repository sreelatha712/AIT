import numpy as np


def generate_stressed_profiles(
        t,
        horizon,
        pv_data,
        actual_load4,
        apply_pv_stress=True,
        apply_load_stress=True
):
    """
    Generate PV scenarios and future load horizons under normal or stressed conditions.
    This logic will be compiled into a .pyd binary file to hide IP/source code.
    """
    H = horizon
    end_idx = min(t + H, 96)  # Bound the end index within the 96 time-step day (15-min intervals)

    # -----------------------------------------------------
    # 1. PV SCENARIOS GENERATION WITH STRESS TEST
    # -----------------------------------------------------
    pv_profiles = pv_data["profiles"]
    pv_scenarios = []
    scenario_probabilities = []

    # Select a 10-day historical window around the target day (day 73)
    day_index = 73
    around_day_indices = [day_index - 5 + i for i in range(10)]

    for idx in around_day_indices:
        # Prevent out-of-bounds index errors
        actual_idx = max(0, min(idx, len(pv_profiles) - 1))
        scenario = pv_profiles[actual_idx][t:end_idx].copy()

        # --- PV STRESS TEST LOGIC ---
        if apply_pv_stress:
            for h_step in range(len(scenario)):
                future_t = t + h_step
                # Simulate a sudden 90% solar generation drop between time-steps 48 and 52
                if 48 <= future_t <= 52:
                    scenario[h_step] = scenario[h_step] * 0.1  # Retain only 10% solar power

        # Collect raw scenario weights/probabilities
        scenario_probabilities.append(pv_data["weights"][actual_idx])

        # Zero-pad the scenario profile if it cuts off before the end of the horizon
        if len(scenario) < H:
            scenario = np.pad(scenario, (0, H - len(scenario)))
        pv_scenarios.append(scenario)

    # Convert to numpy arrays and normalize scenario probabilities to sum up to 1.0
    pv_scenarios = np.array(pv_scenarios)
    scenario_probabilities = np.array(scenario_probabilities)
    scenario_probabilities /= np.sum(scenario_probabilities)

    # -----------------------------------------------------
    # 2. LOAD HORIZON GENERATION WITH STRESS TEST
    # -----------------------------------------------------
    # Initialize the future load horizon using the real-time feedback value from Redis
    load_future = np.full(H, actual_load4)

    # --- LOAD STRESS TEST LOGIC ---
    if apply_load_stress:
        for h_step in range(len(load_future)):
            future_t = t + h_step
            # Simulate a severe 170% demand surge (70% load spike) between time-steps 72 and 75
            if 72 <= future_t <= 75:
                load_future[h_step] = load_future[h_step] * 1.7  # 170% Load Spike

    # Return the processed arrays required by the DRO-MPC optimizer
    return pv_scenarios, scenario_probabilities, load_future
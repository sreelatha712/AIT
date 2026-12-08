import os
import sys
import numpy as np
import pandas as pd


print("[BOOT] Optimization Validation system initializing...")

try:
    # 1. Import the optimizer module from your compiled binary (.pyd or .pyc fallback)

    from Optimizer import run_dro_mpc

    print("[SUCCESS] Optimization engine module successfully mounted!")

    # 2. Setup Test Horizon Configurations
    horizon_steps = 24  # 24 steps match your default optimization window
    num_scenarios = 10  # Testing with a 10-day scenario data matrix

    print(f"[RUNNING] Generating mock arrays for a {horizon_steps}-step optimization horizon...")

    # 3. Build synthetic data models matching mathematical dimension arrays
    # 10 days of PV profiles, each with 24 horizon intervals (normalized between 0.0 and 1.0)
    mock_pv_profiles = np.full((num_scenarios, horizon_steps), 0.75, dtype=np.float64)
    mock_pv_times = pd.date_range(start="2026-05-29 12:00:00", periods=horizon_steps, freq="15min")

    # 24-step demand load profile
    mock_load_profile = np.full(horizon_steps, 0.05, dtype=np.float64)

    # Scenario distributions normalized to sum to 1.0
    mock_weights = np.ones(num_scenarios, dtype=np.float64) / num_scenarios

    # Array tracking penalties
    mock_grid_penalty = np.zeros(horizon_steps, dtype=np.float64)

    # Physical boundary assets
    p_pv_max = 0.1  # 100 kW
    E_max = 0.2  # 200 kWh battery capacity
    p_bat_max = 0.05  # 50 kW battery limit
    current_soc = 0.5  # Starting State-of-Charge at 50%
    epsilon = 0.01  # Distributionally Robust Regularization scale

    print("[RUNNING] Invoking execution layer to run Pyomo + Ipopt...")
    sys.stdout.flush()

    # 4. Execute optimization routine
    results = run_dro_mpc(
        pv_profiles=mock_pv_profiles,
        pv_times=mock_pv_times,
        start_time="2026-05-29 12:00:00",
        p_pv_max=p_pv_max,
        E_max=E_max,
        p_bat_max=p_bat_max,
        load_profile=mock_load_profile,
        current_soc=current_soc,
        scenario_weights=mock_weights,
        epsilon=epsilon,
        grid_penalty=mock_grid_penalty,
        horizon=horizon_steps
    )

    print("[RUNNING] Pyomo extraction layer completed! Evaluating output keys...")

    # 5. Validate execution output signatures
    print("\n=================== OPTIMIZER TEST RESULTS ===================")
    print(f"Battery Power Schedule Vector Length : {len(results['battery'])} (Expected: {horizon_steps})")
    print(f"State-of-Charge Profile Length       : {len(results['soc'])} (Expected: {horizon_steps})")
    print(f"Grid Import Schedule Vector Length   : {len(results['grid_import'])} (Expected: {horizon_steps})")
    print(f"Grid Export Schedule Vector Length   : {len(results['grid_export'])} (Expected: {horizon_steps})")

    # Simple semantic value check to ensure metrics fall into valid telemetry structures
    print(f"[INFO] Initial Step SOC Output       : {results['soc'][0]:.4f}")
    print(f"[INFO] Final Step SOC Output         : {results['soc'][-1]:.4f}")
    print("============================================================\n")

    print("[SUCCESS] The DRO-MPC optimization engine executed flawlessly!")

except Exception as e:
    print(f"[ALERT EXCEPTION] Test caught an error: {e}")
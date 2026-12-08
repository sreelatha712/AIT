import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Core Simulation and Optimization Modules
from PVUncertainityModeling import get_pv_profiles
from Customnetwork import create_custom_network
from Networksimulation import run_simulation
from Optimizer import run_dro_mpc
from GenerateScenarios import generate_stressed_profiles


# =====================================================================
# DATA EXPORT UTILITIES
# =====================================================================

def save_simulation_results(time_results, load4, sgen3, storage2, line13, line13_loss,
                            filename="simulation_results_1_baseline.xlsx"):
    """Compiles all metrics and handles standalone spreadsheet construction."""
    results_df = pd.DataFrame({
        "time": time_results,
        "load4_p_mw": load4,
        "sgen3_p_mw": sgen3,
        "storage2_p_mw": storage2,
        "line13_p_from_mw": line13,
        "line13_pl_mw": line13_loss
    })
    results_df.to_excel(filename, index=False)
    print(f"\n[SUCCESS] Matrix saved cleanly as: {filename}")


# =====================================================================
# VISUALIZATION UTILITIES
# =====================================================================

def plot_optimizer_schedule(time_results, battery_power, battery_soc):
    """Plots internal MPC optimizer allocations and step-by-step SOC tracks."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    ax1.plot(time_results, battery_power, label="Optimizer Battery Power", color="tab:blue")
    ax1.axhline(0, color='black', linestyle='--')
    ax1.set_ylabel("Battery Power (MW)")
    ax1.set_title("Battery Schedule & SOC from DRO-MPC")
    ax1.grid(True)
    ax1.legend()

    ax2.plot(time_results, battery_soc, color="tab:orange", label="Battery SOC")
    ax2.set_ylabel("SOC")
    ax2.set_xlabel("Time")
    ax2.grid(True)
    ax2.legend()

    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def plot_system_energy_balance(time_results, load4, sgen3, storage2, line13, line13_loss):
    """Plots comprehensive grid energy balances."""
    plt.figure(figsize=(14, 6))
    plt.plot(time_results, load4, label="Load 4 (MW)")
    plt.plot(time_results, sgen3, label="SGen 3 (MW)")
    plt.plot(time_results, storage2, label="Storage 2 (MW)")
    plt.plot(time_results, line13, label="Grid")
    plt.plot(time_results, line13_loss, label="Loss (MW)")

    plt.xlabel("Time")
    plt.ylabel("Power (MW)")
    plt.title("Time-Series Results from net.res_*")
    plt.grid(True)
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def plot_network_constraints(time_results, net, all_lines, all_buses, all_trafos, line_limit, voltage_min, voltage_max):
    """Plots system boundary checks like thermal loading and node voltages."""
    # 1. Line Loading Profiles
    plt.figure(figsize=(16, 8))
    for i in range(all_lines.shape[1]):
        plt.plot(time_results, all_lines[:, i], label=net.line.iloc[i]["name"])
    plt.axhline(y=line_limit, color='r', linestyle='--', label='Line Limit')
    plt.xlabel("Time")
    plt.ylabel("Loading (%)")
    plt.title("All Line Loadings")
    plt.grid(True)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    # 2. Bus Voltage Matrix
    plt.figure(figsize=(16, 8))
    for i in range(all_buses.shape[1]):
        plt.plot(time_results, all_buses[:, i], label=net.bus.iloc[i]["name"])
    plt.axhline(y=voltage_max, color='r', linestyle='--', label='Voltage Max')
    plt.axhline(y=voltage_min, color='orange', linestyle='--', label='Voltage Min')
    plt.xlabel("Time")
    plt.ylabel("Voltage (p.u.)")
    plt.title("All Bus Voltages")
    plt.grid(True)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    # 3. Transformer Performance
    if len(net.trafo) > 0 and len(all_trafos) > 0:
        plt.figure(figsize=(14, 6))
        for i in range(all_trafos.shape[1]):
            plt.plot(time_results, all_trafos[:, i], label=net.trafo.iloc[i]["name"])
        plt.axhline(y=100, color='r', linestyle='--', label='Transformer Limit')
        plt.xlabel("Time")
        plt.ylabel("Loading (%)")
        plt.title("Transformer Loading")
        plt.grid(True)
        plt.legend()
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()


# =====================================================================
# MAIN RUNTIME PIPE
# =====================================================================

if __name__ == "__main__":
    # FILE PATH CONFIGURATIONS

    pv_file = r"C:\Users\LF15NS\OneDrive - Aalborg Universitet\Skrivebord\BRD\TARise\AITBUILD2\Data_Custom\RESProfile.csv"
    load_file = r"C:\Users\LF15NS\OneDrive - Aalborg Universitet\Skrivebord\BRD\TARise\AITBUILD2\Data_Custom\LoadProfile_newld4.csv"

    # POWER INFRASTRUCTURE CONFIGURATIONS
    SIMBENCH_CODE = "1-LV-rural1--1-sw"
    PV_NAME = "LV1.101 SGen 3"
    STORAGE_NAME = "LV1.101 Storage 2"
    TARGET_BUS = "LV1.101 Bus 13"
    DISABLED_LOADS = ["LV1.101 Load 5", "LV1.101 Load 12"]

    voltage_min, voltage_max, line_limit = 0.95, 1.05, 100
    SIM_ITER = 96
    pv_name, season, start_time = "PV5", "Winter", "2016-02-23"

    # MATRIX RESOURCE INITIALIZATION
    pv_data = get_pv_profiles(pv_file, pv_name, season)
    pv_profiles = pv_data["profiles"]
    wasserstein_epsilon = pv_data["epsilon"]

    day_index = 73
    pv_day = pv_profiles[day_index]

    load_df = pd.read_csv(load_file, sep=";")
    load_df.columns = load_df.columns.str.strip()
    load_df["time"] = pd.to_datetime(load_df["time"], format="%d.%m.%Y %H:%M")
    load_day_df = load_df[load_df["time"].dt.date == pd.to_datetime(start_time).date()]
    load_day = load_day_df.drop(columns=["time"]).values

    # GRID TOPOLOGY ENGINE SETPOINT
    net = create_custom_network(SIMBENCH_CODE, PV_NAME, STORAGE_NAME, TARGET_BUS, DISABLED_LOADS)
    pv_rating = net.sgen.at[net.sgen[net.sgen.name == PV_NAME].index[0], "p_mw"]
    battery_capacity = net.storage.at[net.storage[net.storage.name == STORAGE_NAME].index[0], "max_e_mwh"]

    H, soc, p_bat_max, eta_ch, eta_dis = 24, 0.8, 0.03345, 0.95, 0.95

    load_profile_map = {
        "LV1.101 Load 1": "L2-A_pload", "LV1.101 Load 2": "H0-C_pload",
        "LV1.101 Load 3": "L1-A_pload", "LV1.101 Load 4": "H0-B_pload",
        "LV1.101 Load 5": "L2-A_pload", "LV1.101 Load 6": "L1-A_pload",
        "LV1.101 Load 7": "L1-A_pload", "LV1.101 Load 8": "L2-A_pload",
        "LV1.101 Load 9": "L2-A_pload", "LV1.101 Load 10": "L1-A_pload",
        "LV1.101 Load 11": "H0-A_pload", "LV1.101 Load 12": "L1-A_pload",
        "LV1.101 Load 13": "L2-A_pload", "LV1.101 Load 14": "Soil_Alternative_2_pload",
    }

    # METRIC LOGGERS
    load4_results, storage2_results, sgen3_results = [], [], []
    line13_results, line13_ploss_results, time_results = [], [], []
    all_line_loading_results, all_bus_voltage_results, all_trafo_loading_results = [], [], []
    optimizer_battery_results, optimizer_soc_results = [], []

    load4_idx = net.load[net.load.name == "LV1.101 Load 4"].index[0]
    sgen3_idx = net.sgen[net.sgen.name == "LV1.101 SGen 3"].index[0]
    storage2_idx = net.storage[net.storage.name == "LV1.101 Storage 2"].index[0]
    line13_idx = net.line[net.line["name"] == "LV1.101 Line 13"].index[0]

    load4_rating = net.load.at[load4_idx, "p_mw"]
    load_name = net.load.at[load4_idx, "name"]
    profile_col = load_profile_map[load_name]

    load4_profile = load_day_df[profile_col].values
    load4_profile_mw = load4_rating * load4_profile * 1.1
    load4_profile_scaled = load4_profile * 1.1
    live_load4_profile_mw = load4_profile_mw.copy()
    load_columns = load_day_df.drop(columns=["time"]).columns
    load4_col_idx = list(load_columns).index(profile_col)

    active_loads = net.user_data["active_loads"]
    load_day_mw = np.zeros((len(load_day_df), len(active_loads)))
    for target_idx, load_bus_idx in enumerate(active_loads):
        l_name = net.load.at[load_bus_idx, "name"]
        csv_col = load_profile_map[l_name]
        load_day_mw[:, target_idx] = load_day_df[csv_col].values * net.load.at[load_bus_idx, "p_mw"]

    # =====================================================================
    # CLOSED LOOP CONTROL LOOP
    # =====================================================================
    #28, 30)
    for t in range(SIM_ITER):
        print(f"\n===== MPC STEP {t} =====")

        pv_now = pv_day[t]
        load_now = load_day[t]
        load_now[load4_col_idx] = load4_profile_scaled[t]
        end_idx = min(t + H, SIM_ITER)

        # -----------------------------------------------------------------
        # INTERACTION POINT: Calling your hidden .pyc routine
        # -----------------------------------------------------------------
        current_step_load4_scalar = live_load4_profile_mw[t]

        # COMPILER ARGUMENT EXACT CORRECTION POINT
        pv_scenarios, scenario_probabilities, load_future = generate_stressed_profiles(
            t=t,
            horizon=H,
            pv_data=pv_data,
            actual_load4=current_step_load4_scalar,  # KEYWORD MATCH: Exact name in your generate.py
            apply_pv_stress=True,  # Stress simulation flags
            apply_load_stress=True
        )

        # DRO BOUND OPTIMIZATION MATRIX COMPUTATION
        result = run_dro_mpc(
            pv_profiles=pv_scenarios,
            pv_times=None,
            start_time=start_time,
            p_pv_max=pv_rating,
            E_max=battery_capacity,
            p_bat_max=p_bat_max,
            load_profile=load_future,
            current_soc=soc,
            horizon=H,
            dt=0.25,
            eta_ch=eta_ch,
            eta_dis=eta_dis,
            soc_min=0.2,
            soc_max=0.9,
            scenario_weights=scenario_probabilities,
            epsilon=wasserstein_epsilon
        )

        battery_power = result["battery"][0]
        soc = result["soc"][0]
        optimizer_battery_results.append(battery_power)
        optimizer_soc_results.append(soc)

        storage_day_now = np.array([-(battery_power)])
        load_now = load_day_mw[t].copy()
        pv_now_mw = pv_now * pv_rating

        if 48 <= t <= 52:
            print(f"!!! STRESS TEST ACTIVE AT STEP {t} !!!")
            pv_now_mw= pv_now_mw* 0.1  # decrease solar by 90%
        if 72 <= t <= 75:
          #increase load by 70%
           load_now[load4_col_idx] = load_now[load4_col_idx] * 1.7

        # RUNNING RUNTIME POWER SIMULATION
        net = run_simulation(net=net, pv_profile=pv_now_mw, storage_profile=storage_day_now, load_profile=load_now)

        print("\n----- PF RESULTS -----")

        p_actual_mw = net.res_storage.at[storage2_idx, "p_mw"]
        if abs(p_actual_mw) < 1e-3:
            p_actual_mw = 0.0

        dt_hours = 0.25
        actual_load4_sim_mw = net.res_load.at[load4_idx, "p_mw"]
        live_load4_profile_mw[t] = actual_load4_sim_mw

        print(f"Feedback Step {t} -> Captured Actual Load 4: {actual_load4_sim_mw:.4f} MW")

        if p_actual_mw > 0:
            soc += (dt_hours * eta_ch * p_actual_mw) / battery_capacity
        else:
            soc -= (dt_hours * abs(p_actual_mw)) / (eta_dis * battery_capacity)

        soc = max(0.35, min(soc, 0.9))
        print(f"Feedback Step {t} Complete. Actual storage power: {p_actual_mw:.6f} MW. Next Step SOC: {soc:.3f}")

        # LOG HISTORY
        time_results.append(load_day_df["time"].iloc[t])
        load4_results.append(net.res_load.at[load4_idx, "p_mw"])
        sgen3_results.append(net.res_sgen.at[sgen3_idx, "p_mw"])
        storage2_results.append(net.res_storage.at[storage2_idx, "p_mw"])
        line13_results.append(net.res_line.at[line13_idx, "p_from_mw"])
        line13_ploss_results.append(net.res_line.at[line13_idx, "pl_mw"])
        all_line_loading_results.append(net.res_line.loading_percent.values.copy())
        all_bus_voltage_results.append(net.res_bus.vm_pu.values.copy())
        if len(net.trafo) > 0:
            all_trafo_loading_results.append(net.res_trafo.loading_percent.values.copy())

    # CONVERT TRACE LISTS TO NDARRAYS
    all_line_loading_results = np.array(all_line_loading_results)
    all_bus_voltage_results = np.array(all_bus_voltage_results)
    all_trafo_loading_results = np.array(all_trafo_loading_results)

    # =====================================================================
    # POST-PROCESSING PIPELINE EXECUTION
    # =====================================================================
    # Excel Report Export Call
    save_simulation_results(
        time_results, load4_results, sgen3_results,
        storage2_results, line13_results, line13_ploss_results
    )

    # Graphic Dashboard Triggers
    plot_optimizer_schedule(time_results, optimizer_battery_results, optimizer_soc_results)

    plot_system_energy_balance(
        time_results, load4_results, sgen3_results,
        storage2_results, line13_results, line13_ploss_results
    )

    plot_network_constraints(
        time_results, net, all_line_loading_results,
        all_bus_voltage_results, all_trafo_loading_results,
        line_limit, voltage_min, voltage_max
    )

    print("\n--- Final Bus Voltages ---")
    print(net.res_bus)
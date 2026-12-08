
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from RealTimeTesting.RealTimeTesting1.PVUncertainityModeling import get_pv_profiles
from RealTimeTesting.RealTimeTesting1.Customnetwork import create_custom_network
from RealTimeTesting.RealTimeTesting1.Networksimulation import run_simulation
from RealTimeTesting.RealTimeTesting1.Optimizer import run_dro_mpc

# ====================================================
#  PROFILE FILES
#  ===================================================

pv_file = r"C:\Users\LF15NS\OneDrive - Aalborg Universitet\Skrivebord\BRD\TARise\AIT\Data_Custom\RESProfile.csv"
load_file = r"C:\Users\LF15NS\OneDrive - Aalborg Universitet\Skrivebord\BRD\TARise\AIT\Data_Custom\LoadProfile_newld4.csv"
#storage_file = r"C:\Users\LF15NS\OneDrive - Aalborg Universitet\Skrivebord\BRD\TARise\AIT\Data_Custom\StorageProfile.csv"
# LoadProfile
# LoadProfile_newLoadProfile _newld4
# =====================================================
# NETWORK SETTINGS
# =====================================================

SIMBENCH_CODE = "1-LV-rural1--1-sw"

PV_NAME = "LV1.101 SGen 3"

STORAGE_NAME = "LV1.101 Storage 2"

TARGET_BUS = "LV1.101 Bus 13"

DISABLED_LOADS = [
    "LV1.101 Load 5",
    "LV1.101 Load 12"
]

#######   System Parameters  ##########

voltage_min = 0.95

voltage_max = 1.05

line_limit = 100

SIM_ITER = 96
##### PV settings  ##################
pv_name = "PV5"
season = "Winter"
start_time = "2016-02-23"

########### calling PV uncertianity modelling  #############
pv_data = get_pv_profiles(pv_file, pv_name, season)
pv_profiles = pv_data["profiles"]
scenario_weights = pv_data["weights"]

wasserstein_epsilon = pv_data["epsilon"]
# pv_profiles = pv_data["best"]
# pv_profiles = pv_data["worst"]

day_index = 73  # this is index date for the summer 13-8-2016 we can change it

pv_day = pv_profiles[day_index]  # pv profile for hta tday

# pv_day = pv_profiles
### load profiles
load_df = pd.read_csv(load_file, sep=";")
load_df.columns = load_df.columns.str.strip()
load_df["time"] = pd.to_datetime(
    load_df["time"],
    format="%d.%m.%Y %H:%M"
)

load_day_df = load_df[
    load_df["time"].dt.date == pd.to_datetime(start_time).date()
    ]

load_day = load_day_df.drop(columns=["time"]).values

### storage profiles
'''
storage_df = pd.read_csv(storage_file, sep=";")
storage_df.columns = storage_df.columns.str.strip()

storage_df["time"] = pd.to_datetime(
    storage_df["time"],
    format="%d.%m.%Y %H:%M"
)

storage_day_df = storage_df[
    storage_df["time"].dt.date == pd.to_datetime(start_time).date()
    ]

storage_day = storage_day_df.drop(columns=["time"]).values
'''
# Create ONCE
net = create_custom_network(
    SIMBENCH_CODE,
    PV_NAME,
    STORAGE_NAME,
    TARGET_BUS,
    DISABLED_LOADS
)
# object creation for optimizer

pv_rating = net.sgen.at[
    net.sgen[net.sgen.name == PV_NAME].index[0],
    "p_mw"
]
battery_capacity = net.storage.at[
    net.storage[net.storage.name == STORAGE_NAME].index[0],
    "max_e_mwh"
]

H = 24

soc = 0.8

p_bat_max = 0.03345

eta_ch = 0.95
eta_dis = 0.95
# =========================================================
# LOAD MAPPING
# =========================================================
load_profile_map = {
    "LV1.101 Load 1": "L2-A_pload",
    "LV1.101 Load 2": "H0-C_pload",
    "LV1.101 Load 3": "L1-A_pload",
    "LV1.101 Load 4": "H0-B_pload",
    "LV1.101 Load 5": "L2-A_pload",
    "LV1.101 Load 6": "L1-A_pload",
    "LV1.101 Load 7": "L1-A_pload",
    "LV1.101 Load 8": "L2-A_pload",
    "LV1.101 Load 9": "L2-A_pload",
    "LV1.101 Load 10": "L1-A_pload",
    "LV1.101 Load 11": "H0-A_pload",
    "LV1.101 Load 12": "L1-A_pload",
    "LV1.101 Load 13": "L2-A_pload",
    "LV1.101 Load 14": "Soil_Alternative_2_pload",
}

pv_profile_map = {"LV1.101 SGen 3": "PV5"}
storage_profile_map = {"LV1.101 Storage 2": "Storage_PV5_L2-A"}

## RUN SIMULATION TO RUN FOR 96 TIME Steps

load4_results = []
storage2_results = []
sgen3_results = []
line13_results = []
time_results = []
line13_ploss_results = []
all_line_loading_results = []
all_bus_voltage_results = []
all_trafo_loading_results = []
optimizer_battery_results = []
optimizer_soc_results = []

load4_idx = net.load[net.load.name == "LV1.101 Load 4"].index[0]
sgen3_idx = net.sgen[net.sgen.name == "LV1.101 SGen 3"].index[0]
storage2_idx = net.storage[net.storage.name == "LV1.101 Storage 2"].index[0]
line13_idx = net.line[net.line["name"] == "LV1.101 Line 13"].index[0]
# Rated load power (MW)
load4_rating = net.load.at[load4_idx, "p_mw"]

# Get the network load name
load_name = net.load.at[load4_idx, "name"]

# Map network name -> CSV column name
profile_col = load_profile_map[load_name]

# Extract profile from CSV
load4_profile = load_day_df[profile_col].values
# Actual load profile in MW
load4_profile_mw = load4_rating * load4_profile * 1.1
load4_profile_scaled = load4_profile * 1.1
# Create a live feedback tracker array for the optimizer  intailisation---
live_load4_profile_mw = load4_profile_mw.copy()
load_columns = load_day_df.drop(columns=["time"]).columns

load4_col_idx = list(load_columns).index(profile_col)

active_loads = net.user_data["active_loads"]
load_day_mw = np.zeros((len(load_day_df), len(active_loads)))
for target_idx, load_bus_idx in enumerate(active_loads):
    l_name = net.load.at[load_bus_idx, "name"]
    csv_col = load_profile_map[l_name]

    profile_values = load_day_df[csv_col].values
    rated_p = net.load.at[load_bus_idx, "p_mw"]
    load_day_mw[:, target_idx] = profile_values * rated_p
# SIM_ITER 28, 30 16, 80
for t in range(28, 30) :

    print(f"\n===== MPC STEP {t} =====")

    # ---------------------------------------------
    # SHIFTED HORIZON (ROLLING WINDOW)
    # ---------------------------------------------

    pv_now = pv_day[t]
    load_now = load_day[t]
    load_now[load4_col_idx] = load4_profile_scaled[t]

    # ============================================
    # PREPARE PV SCENARIOS
    # ============================================

    end_idx = min(
        t + H,
        SIM_ITER
    )

    # Use several uncertain PV scenarios

    pv_scenarios = []
    scenario_probabilities = []

    around_day_indices = [day_index - 5 + i for i in range(10)]

    for idx in around_day_indices:
        # Safely index loop bounds condition checker
        actual_idx = max(0, min(idx, len(pv_profiles) - 1))
        scenario = pv_profiles[actual_idx][t:end_idx].copy()

        # update for stress test
        # for h_step in range(len(scenario)):
        #    future_t = t + h_step
        #    if 48 <= future_t <= 52:
        #          scenario[h_step] = scenario[h_step] * 0.1  # decrease solar by 90%
        scenario_probabilities.append(
            scenario_weights[actual_idx]
        )

        # padding
        if len(scenario) < H:
            scenario = np.pad(
                scenario,
                (0, H - len(scenario))
            )

        pv_scenarios.append(scenario)

    pv_scenarios = np.array(pv_scenarios)
    scenario_probabilities = np.array(
        scenario_probabilities
    )

    scenario_probabilities = (
            scenario_probabilities
            /
            np.sum(scenario_probabilities)
    )

    # ============================================
    # LOAD HORIZON
    # ============================================
    load_future = live_load4_profile_mw[t:end_idx].copy()
    # load_future = load4_profile_mw[t:end_idx]

    # Stress test
    # for h_step in range(len(load_future)):
    #   future_t = t + h_step
    #   if 72 <= future_t <= 75:
    #       load_future[h_step] = load_future[h_step] * 1.5 # increase load by 250%

    if len(load_future) < H:
        load_future = np.pad(
            load_future,
            (0, H - len(load_future)),
            mode="edge"
        )



    # ============================================
    # RUN DRO MPC
    # ============================================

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

    # ============================================
    # APPLY FIRST MPC ACTION
    # ============================================

    battery_power = result["battery"][0]

    soc = result["soc"][0]

    optimizer_battery_results.append(
        battery_power
    )

    optimizer_soc_results.append(
        soc
    )

    #############################################
    # overwrite existing variables
    #############################################
    #output setpoint of the battery from the optimiser
    storage_day_now = np.array([-(battery_power)])

    load_now = load_day_mw[t].copy() # all active loads  in mw
    pv_now_mw = pv_now * pv_rating # all active PV gen in mw

    # if 48 <= t <= 52:
    #    print(f"!!! STRESS TEST ACTIVE AT STEP {t} !!!")
    #    pv_now = pv_now * 0.1  # decrease solar by 90%
    # if 72 <= t <= 75:
    #   #increase load by 70%
    #   load_now[load4_col_idx] = load_now[load4_col_idx] * 1.7

    ######  Power flow #################

    net = run_simulation(
        net=net,
        pv_profile=pv_now_mw,
        storage_profile=storage_day_now,
        load_profile=load_now
    )
    # ============================================
    # POWER FLOW RESULTS
    # ============================================

    print("\n----- PF RESULTS -----")

    # =========================================================
    # =========================================================
    # 2. CLOSED-LOOP FEEDBACK: Update SOC using actual Power Flow
    # =========================================================
    p_actual_mw = net.res_storage.at[storage2_idx, "p_mw"]

    if abs(p_actual_mw) < 1e-3:
        p_actual_mw = 0.0

    dt_hours = 0.25  # 15-minute time steps

    # =========================================================
    # CLOSED-LOOP FEEDBACK: CORRECTION BASED ON PANDAPOWER STORAGE RULE
    # =========================================================
    # Pandapower calculation tarvata, Load 4 active power index input ni capture chestundi
    actual_load4_sim_mw = net.res_load.at[load4_idx, "p_mw"]

    # Ee feedback value ni pure ga live tracker lo feed cheyyandi
    live_load4_profile_mw[t] = actual_load4_sim_mw

    print(f"Feedback Step {t} -> Captured Actual Load 4: {actual_load4_sim_mw:.4f} MW")

    # Pandapower storage: p_actual_mw > 0 means Charging, p_actual_mw < 0 Discharging
    if p_actual_mw > 0:
        # Real-time Charging State
        actual_charge_power = p_actual_mw
        soc_delta = (dt_hours * eta_ch * actual_charge_power) / battery_capacity
        soc = soc + soc_delta  # Charging increases SOC
    else:
        # Real-time Discharging State
        actual_discharge_power = abs(p_actual_mw)
        soc_delta = (dt_hours * actual_discharge_power) / (eta_dis * battery_capacity)
        soc = soc - soc_delta  # Discharging decreases SOC

    # Ensure physical tracking variables respect system constraints due to rounding
    soc = max(0.35, min(soc, 0.9))

    print(f"Feedback Step {t} Complete. Actual storage power: {p_actual_mw:.6f} MW. Next Step SOC: {soc:.3f}")

    # --------------------------------------------
    # STORE RESULTS
    # --------------------------------------------

    # ============================================
    # Save results from net.res_*
    # ============================================

    time_results.append(load_day_df["time"].iloc[t])

    load4_results.append(
        net.res_load.at[load4_idx, "p_mw"]
    )

    sgen3_results.append(
        net.res_sgen.at[sgen3_idx, "p_mw"]
    )

    storage2_results.append(
        net.res_storage.at[storage2_idx, "p_mw"]
    )

    line13_results.append(
        net.res_line.at[line13_idx, "p_from_mw"]
    )

    line13_ploss_results.append(
        net.res_line.at[line13_idx, "pl_mw"]
    )

    # Store all line loadings
    all_line_loading_results.append(
        net.res_line.loading_percent.values.copy()
    )

    # Store all bus voltages
    all_bus_voltage_results.append(
        net.res_bus.vm_pu.values.copy()
    )

    # Store transformer loading
    if len(net.trafo) > 0:
        all_trafo_loading_results.append(
            net.res_trafo.loading_percent.values.copy()
        )

# DataFramefor results to save
results_df = pd.DataFrame({
    "time": time_results,
    "load4_p_mw": load4_results,
    "sgen3_p_mw": sgen3_results,
    "storage2_p_mw": storage2_results,
    "line13_p_from_mw": line13_results,
    "line13_pl_mw": line13_ploss_results
})

# Export to Excel
results_df.to_excel("simulation_results_1_baseline.xlsx", index=False)

print("Excel file saved as simulation_results_1.xlsx")

# ============================================
# CONVERT TO NUMPY ARRAYS
# ============================================

all_line_loading_results = np.array(
    all_line_loading_results
)

all_bus_voltage_results = np.array(
    all_bus_voltage_results
)

all_trafo_loading_results = np.array(
    all_trafo_loading_results
)
# ============================================
# PLOT RESULTS
# ============================================
############afteroptimiser schdule
# ============================================
# PLOT OPTIMIZER BATTERY SCHEDULE
# ============================================

plt.figure(figsize=(14, 6))

plt.plot(
    time_results,
    optimizer_battery_results,
    label="Optimizer Battery Power"
)

plt.axhline(
    y=0,
    color='black',
    linestyle='--'
)

plt.xlabel("Time")

plt.ylabel("Battery Power (MW)")

plt.title("Battery Schedule from DRO-MPC")

plt.grid(True)

plt.legend()

plt.xticks(rotation=45)

plt.tight_layout()

plt.show()

plt.figure(figsize=(14, 5))
plt.plot(time_results, optimizer_soc_results)
plt.grid(True)
plt.ylabel("SOC")
plt.title("Battery SOC")
plt.show()

##############################whole system
plt.figure(figsize=(14, 6))

plt.plot(time_results, load4_results, label="Load 4 (MW)")

plt.plot(time_results, sgen3_results, label="SGen 3 (MW)")

plt.plot(time_results, storage2_results, label="Storage 2 (MW)")

plt.plot(time_results, line13_results,
         label="Grid")

plt.plot(time_results, line13_ploss_results,
         label=" Loss (MW)")

plt.xlabel("Time")
plt.ylabel("Power (MW)")
plt.title("Time-Series Results from net.res_*")

plt.grid(True)
plt.legend()

plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

# ============================================
# PLOT ALL LINE LOADINGS
# ============================================

plt.figure(figsize=(16, 8))

for i in range(all_line_loading_results.shape[1]):
    line_name = net.line.iloc[i]["name"]

    plt.plot(
        time_results,
        all_line_loading_results[:, i],
        label=line_name
    )

plt.axhline(
    y=line_limit,
    color='r',
    linestyle='--',
    label='Line Limit'
)

plt.xlabel("Time")

plt.ylabel("Loading (%)")

plt.title("All Line Loadings")

plt.grid(True)

plt.legend(
    bbox_to_anchor=(1.05, 1),
    loc='upper left',
    fontsize=8
)

plt.xticks(rotation=45)

plt.tight_layout()

plt.show()

# ============================================
# PLOT ALL BUS VOLTAGES
# ============================================

plt.figure(figsize=(16, 8))

for i in range(all_bus_voltage_results.shape[1]):
    bus_name = net.bus.iloc[i]["name"]

    plt.plot(
        time_results,
        all_bus_voltage_results[:, i],
        label=bus_name
    )

plt.axhline(
    y=voltage_max,
    color='r',
    linestyle='--',
    label='Voltage Max'
)

plt.axhline(
    y=voltage_min,
    color='orange',
    linestyle='--',
    label='Voltage Min'
)

plt.xlabel("Time")

plt.ylabel("Voltage (p.u.)")

plt.title("All Bus Voltages")

plt.grid(True)

plt.legend(
    bbox_to_anchor=(1.05, 1),
    loc='upper left',
    fontsize=8
)

plt.xticks(rotation=45)

plt.tight_layout()

plt.show()

# ============================================
# PLOT TRANSFORMER LOADING
# ============================================

if len(net.trafo) > 0:

    plt.figure(figsize=(14, 6))

    for i in range(all_trafo_loading_results.shape[1]):
        trafo_name = net.trafo.iloc[i]["name"]

        plt.plot(
            time_results,
            all_trafo_loading_results[:, i],
            label=trafo_name
        )

    plt.axhline(
        y=100,
        color='r',
        linestyle='--',
        label='Transformer Limit'
    )

    plt.xlabel("Time")

    plt.ylabel("Loading (%)")

    plt.title("Transformer Loading")

    plt.grid(True)

    plt.legend()

    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.show()

print(net.res_bus)

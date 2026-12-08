import simbench as sb
import pandapower as pp

import pandas as pd
import numpy as np

import pandapower as pp

def run_simulation(
    net,
    pv_profile,
    storage_profile,
    load_profile

):

    sgen_idx = net.user_pf_data["sgen_idx"]
    storage_idx = net.user_pf_data["storage_idx"]

    pv_rating = net.user_pf_data["pv_rating"]
    storage_rating = net.user_pf_data["storage_rating"]

    # Apply load profile
    active_loads = net.user_data["active_loads"]
    base_loads = net.user_data["base_loads"]


    net.load.loc[
        active_loads,
        "p_mw"
    ] =     load_profile


    # Apply PV
    if isinstance(pv_profile, np.ndarray):
        net.sgen.at[sgen_idx, "p_mw"] = float(pv_profile[0])
    else:
        net.sgen.at[sgen_idx, "p_mw"] = float(pv_profile)

    # Apply storage
    if isinstance(storage_profile, np.ndarray):
        net.storage.at[storage_idx, "p_mw"] = float(storage_profile[0])
    else:
        net.storage.at[storage_idx, "p_mw"] = float(storage_profile)
    # Run power flow
    try:

        pp.runpp(net, max_iteration=100, init="auto")
    except pp.LoadflowNotConverged:
        print(
            f"!!! WARNING: Power flow did not converge with Newton-Raphson at this step. Trying Gauss-Seidel Method !!!")

        pp.runpp(net, algorithm="gs", max_iteration=100)


    return net
import simbench as sb
import pandapower as pp

import pandas as pd
import numpy as np


def create_custom_network(
    SIMBENCH_CODE,
    PV_NAME,
    STORAGE_NAME,
    TARGET_BUS,
    DISABLED_LOADS
):

    net = sb.get_simbench_net(SIMBENCH_CODE)

    # Disable all
    net.sgen["in_service"] = False
    net.storage["in_service"] = False

    # Only the PV at the node we are intereted in activated
    sgen_idx = net.sgen[
        net.sgen["name"] == PV_NAME
    ].index[0]

    net.sgen.at[sgen_idx, "in_service"] = True

    # Storage # Only the Storage at the node we are intereted in activated
    storage_idx = net.storage[
        net.storage["name"] == STORAGE_NAME
    ].index[0]

    net.storage.at[
        storage_idx,
        "in_service"
    ] = True

    # Move storage to the node we have pv and load
    target_bus_idx = net.bus[
        net.bus["name"] == TARGET_BUS
    ].index[0]

    net.storage.at[
        storage_idx,
        "bus"
    ] = target_bus_idx

    # Disable loads .these loada re disabled to concetrate on the node we are interested in
    net.load.loc[
        net.load["name"].isin(DISABLED_LOADS),
        "in_service"
    ] = False

    # Save useful metadata
    net.user_pf_data = {

        "sgen_idx": sgen_idx,
        "storage_idx": storage_idx,

        "pv_rating":
            abs(net.sgen.at[sgen_idx, "p_mw"]),

        "storage_rating":
            abs(net.storage.at[storage_idx, "p_mw"])
    }

    base_loads = net.load["p_mw"].copy()

    active_loads = net.load[
        net.load["in_service"]
    ].index

    net.user_data = {
        "base_loads": base_loads,
        "active_loads": active_loads
    }

    return net
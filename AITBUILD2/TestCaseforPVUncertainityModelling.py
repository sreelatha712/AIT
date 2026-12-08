import os
import sys

print("[BOOT] Validation system initializing...")

try:
    # Testing the fresh generated .pyd
    from PVUncertainityModeling import get_pv_profiles

    print("[SUCCESS] New compiled .pyd safely mounted with plugins hooks!")

    # Give your data file location here
    pv_file = r"C:\Users\LF15NS\OneDrive - Aalborg Universitet\Skrivebord\BRD\TARise\AIT\Data_Custom\RESProfile.csv"

    # Run test
    res = get_pv_profiles(file_path=pv_file, pv_name="PV5", season="Winter")
    print(
        f"[VERIFIED DONE] Function returned data structure array successfully! Profiles count: {len(res['profiles'])}")

except Exception as e:
    print(f"[ALERT EXCEPTION CAUGHT] Dynamic dependency failed at core layer: {e}")
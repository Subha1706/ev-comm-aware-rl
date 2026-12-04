import os, ast, json
import pandas as pd
import numpy as np

REQUIRED = [
    "connectionTime","disconnectTime","doneChargingTime",
    "kWhDelivered","stationID","spaceID","siteID","userInputs"
]

def parse_user_inputs(x):
    if pd.isna(x):
        return {}
    if isinstance(x, dict):
        return x
    s = str(x)
    try:
        v = ast.literal_eval(s)
        return v if isinstance(v, dict) else {}
    except Exception:
        return {}

def load_sessions(path, site):
    df = pd.read_csv(path)
    missing=[c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{site}: missing columns: {missing}")
    for c in ["connectionTime","disconnectTime","doneChargingTime"]:
        df[c]=pd.to_datetime(df[c], errors="coerce", utc=True)
    df["kWhDelivered"]=pd.to_numeric(df["kWhDelivered"], errors="coerce")
    df=df.dropna(subset=["connectionTime","disconnectTime","kWhDelivered"]).copy()
    df=df[df["disconnectTime"]>=df["connectionTime"]].copy()
    df["session_hours"]=(df["disconnectTime"]-df["connectionTime"]).dt.total_seconds()/3600.0
    df["done_hours"]=(df["doneChargingTime"]-df["connectionTime"]).dt.total_seconds()/3600.0
    df["user_dict"]=df["userInputs"].apply(parse_user_inputs)
    # ACN user-input keys can vary in capitalization; normalize common keys.
    def get(d, *keys):
        for k in keys:
            if k in d and d[k] is not None:
                return d[k]
        return np.nan
    df["kWhRequested"]=df["user_dict"].apply(lambda d:get(d,"kWhRequested","kWh_requested","kWh requested"))
    df["requestedDeparture"]=df["user_dict"].apply(lambda d:get(d,"requestedDeparture","requested_departure"))
    df["minutesAvailable"]=df["user_dict"].apply(lambda d:get(d,"minutesAvailable","minutes_available"))
    df["milesRequested"]=df["user_dict"].apply(lambda d:get(d,"milesRequested","miles_requested"))
    df["WhPerMile"]=df["user_dict"].apply(lambda d:get(d,"WhPerMile","wh_per_mile"))
    df["kWhRequested"]=pd.to_numeric(df["kWhRequested"], errors="coerce")
    df["minutesAvailable"]=pd.to_numeric(df["minutesAvailable"], errors="coerce")
    # Robust requested energy fallback.
    df["energy_required"]=df["kWhRequested"].where(df["kWhRequested"].notna(), df["kWhDelivered"])
    df["energy_required"]=df["energy_required"].clip(lower=0.1)
    df["session_hours"]=df["session_hours"].clip(lower=0.05, upper=24)
    df=df.reset_index(drop=True)
    return df

def load_combined(caltech_path, jpl_path):
    cal=load_sessions(caltech_path,"caltech")
    jpl=load_sessions(jpl_path,"jpl")
    cal["site_name"]="caltech"
    jpl["site_name"]="jpl"
    return pd.concat([cal,jpl], ignore_index=True)

if __name__=="__main__":
    import sys
    cal=sys.argv[1] if len(sys.argv)>1 else "../caltech_local_sessions.csv"
    jpl=sys.argv[2] if len(sys.argv)>2 else "../jpl_local_sessions.csv"
    df=load_combined(cal,jpl)
    print(df[["site_name","stationID","connectionTime","disconnectTime","kWhDelivered","energy_required"]].head())
    print("Rows:",len(df))

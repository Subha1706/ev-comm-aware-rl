from config import Config, DATA_PATHS
from train_common import make_data
from acn_timeseries import ACNTimeSeriesStore

cfg=Config(n_evs=5, episodes=1)
print("Caltech:", DATA_PATHS["caltech"])
print("JPL:", DATA_PATHS["jpl"])
store=ACNTimeSeriesStore(cfg.timeseries_root)
print("Indexed ACN time-series files:", len(store.index))
for site in ["caltech","jpl"]:
    cfg.dataset_site=site
    df=make_data(cfg)
    print(site, "sessions:", len(df), "coverage:", round(df.sessionID.astype(str).map(store.has).mean()*100,2), "%")
    sid=df.sessionID.iloc[0]
    tr=store.load(sid)
    print("sample session:", sid)
    print(tr.head(3).to_string(index=False))
print("Smoke test passed.")

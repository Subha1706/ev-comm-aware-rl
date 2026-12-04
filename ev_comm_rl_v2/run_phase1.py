from config import Config
from train_common import train_feedforward, save_results

# Phase 1: unchanged TD3 under communication impairment.
# Run this before CA-TD3/GRU-TD3/CA-GRU-TD3.
cfg=Config(episodes=60, n_evs=20, dataset_site="caltech")
conditions=[
    ("E0",0,0.00),
    ("E1",50,0.00),
    ("E2",100,0.00),
    ("E3",200,0.00),
    ("E4",0,0.01),
    ("E5",0,0.05),
    ("E6",0,0.10),
    ("E7",100,0.05),
    ("E8",200,0.10),
]
for name,delay,loss in conditions:
    print(f"Running {name}: delay={delay} ms, loss={loss}")
    df,_=train_feedforward(cfg,delay,loss,comm_features=False,seed=42)
    save_results(df,f"results/{name}_TD3.csv")
print("Phase 1 complete.")

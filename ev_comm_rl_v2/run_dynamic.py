from config import Config
from train_common import train_recurrent, save_results

cfg=Config(episodes=80,n_evs=20,dataset_site="caltech")
df,_=train_recurrent(cfg,0,0,comm_features=True,seed=42,dynamic=True)
save_results(df,"results/DYNAMIC_CA_GRU_TD3.csv")
print("Dynamic communication experiment complete.")

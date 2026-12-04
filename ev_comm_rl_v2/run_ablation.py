from config import Config
from train_common import train_feedforward, train_recurrent, save_results

cfg=Config(episodes=80,n_evs=20,dataset_site="caltech",delay_ms=100,packet_loss=0.05)

experiments=[
    ("B1_TD3",False,False),
    ("B2_CA_TD3",True,False),
    ("B3_GRU_TD3",False,True),
    ("B4_CA_GRU_TD3",True,True),
]
for name,comm,gru in experiments:
    print("Running",name)
    if gru:
        df,_=train_recurrent(cfg,cfg.delay_ms,cfg.packet_loss,comm_features=comm,seed=42)
    else:
        df,_=train_feedforward(cfg,cfg.delay_ms,cfg.packet_loss,comm_features=comm,seed=42)
    save_results(df,f"results/{name}.csv")
print("Ablation complete.")

"""Paper-oriented ablation: 4 models x multiple seeds at a fixed communication condition."""
from config import Config
from train_common import train_feedforward, train_recurrent, save_results, summarize
import pandas as pd, os

cfg=Config(episodes=80,n_evs=20,dataset_site='caltech',delay_ms=100,packet_loss=0.05)
seeds=[42,123,2024]
experiments=[('B1_TD3',False,False),('B2_CA_TD3',True,False),('B3_GRU_TD3',False,True),('B4_CA_GRU_TD3',True,True)]
os.makedirs('results_v2',exist_ok=True)
summary=[]
for name,comm,gru in experiments:
    for seed in seeds:
        print(f'Running {name}, seed={seed}')
        ck=f'results_v2/checkpoints/{name}_seed{seed}.pt'
        if gru:
            df,_=train_recurrent(cfg,cfg.delay_ms,cfg.packet_loss,comm_features=comm,seed=seed,save_checkpoint=ck)
        else:
            df,_=train_feedforward(cfg,cfg.delay_ms,cfg.packet_loss,comm_features=comm,seed=seed,save_checkpoint=ck)
        save_results(df,f'results_v2/{name}_seed{seed}.csv')
        summary.append(summarize(df,name,seed))
pd.DataFrame(summary).to_csv('results_v2/ablation_summary.csv',index=False)
print('Ablation V2 complete. See results_v2/ablation_summary.csv')

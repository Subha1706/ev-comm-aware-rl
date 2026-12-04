"""Strict OOD: train once, freeze the checkpoint, then evaluate unseen conditions."""
from config import Config
from train_common import train_recurrent, evaluate_recurrent, save_results
import os

cfg=Config(episodes=80,n_evs=20,dataset_site='caltech',delay_ms=100,packet_loss=0.05)
os.makedirs('results_v2/ood',exist_ok=True)
ck='results_v2/checkpoints/B4_CA_GRU_TD3_ood_train.pt'
train_df,_=train_recurrent(cfg,100,0.05,comm_features=True,seed=42,save_checkpoint=ck)
save_results(train_df,'results_v2/ood/train_100ms_5pct.csv')

tests=[('C1',25,0.01),('C2',75,0.03),('C3',150,0.07),('C4',200,0.10),('C5',300,0.15)]
for name,d,l in tests:
    print(f'Evaluating frozen checkpoint: {name}, {d} ms, {l}')
    out=evaluate_recurrent(cfg,ck,d,l,comm_features=True,seed=1000,episodes=20)
    save_results(out,f'results_v2/ood/{name}_CA_GRU_TD3.csv')
print('Strict OOD evaluation complete.')

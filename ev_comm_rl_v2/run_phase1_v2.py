"""Communication stress test for vanilla TD3. Includes multi-seed evaluation."""
from config import Config
from train_common import train_feedforward, save_results
import os

cfg=Config(episodes=60,n_evs=20,dataset_site='caltech')
conditions=[('E0',0,0.00),('E1',50,0.00),('E2',100,0.00),('E3',200,0.00),
            ('E4',0,0.01),('E5',0,0.05),('E6',0,0.10),('E7',100,0.05),('E8',200,0.10)]
seeds=[42,123,2024]
os.makedirs('results_v2/phase1',exist_ok=True)
for name,delay,loss in conditions:
    for seed in seeds:
        print(f'Running {name}: delay={delay} ms, loss={loss}, seed={seed}')
        df,_=train_feedforward(cfg,delay,loss,comm_features=False,seed=seed)
        save_results(df,f'results_v2/phase1/{name}_seed{seed}.csv')
print('Phase 1 V2 complete.')

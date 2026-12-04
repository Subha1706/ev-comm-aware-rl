from config import Config
from train_common import train_feedforward, train_recurrent, save_results

# Train/evaluate configurations should ideally be separated in a final implementation.
# This script provides a compact test sweep. For a strict OOD study, save a trained
# checkpoint and evaluate without further learning on C1-C5.
cfg=Config(episodes=50,n_evs=20,dataset_site="caltech")
tests=[("C1",25,0.01),("C2",75,0.03),("C3",100,0.05),("C4",150,0.07),("C5",200,0.10)]
for name,d,l in tests:
    df,_=train_recurrent(cfg,d,l,comm_features=True,seed=42)
    save_results(df,f"results/{name}_CA_GRU_TD3.csv")
print("OOD sweep complete. For publication, convert this into checkpointed train/evaluate mode.")

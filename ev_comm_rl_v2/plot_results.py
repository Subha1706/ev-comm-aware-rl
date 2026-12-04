import glob, os
import pandas as pd
import matplotlib.pyplot as plt

files=glob.glob("results/E*_TD3.csv")
if not files:
    print("Run run_phase1.py first.")
    raise SystemExit

plt.figure(figsize=(9,5))
for f in sorted(files):
    d=pd.read_csv(f)
    plt.plot(d["episode"],d["reward"],label=os.path.basename(f).replace("_TD3.csv",""))
plt.xlabel("Episode")
plt.ylabel("Episode reward")
plt.title("TD3 under communication conditions")
plt.legend()
plt.tight_layout()
plt.savefig("results/phase1_rewards.png",dpi=180)
print("Saved results/phase1_rewards.png")

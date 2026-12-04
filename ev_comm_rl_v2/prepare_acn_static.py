"""Download the ACN-Data Static repository (selected Caltech/JPL folders).

Requires git. This uses sparse checkout so you do not need every site in the
85k-session snapshot. Run from the project directory:
    python prepare_acn_static.py
"""
from pathlib import Path
import subprocess
from config import ROOT, TIMESERIES_ROOT

REPO = 'https://github.com/tongxin-li/ACN-Data-Static.git'

def run(cmd, cwd=None):
    print('>', ' '.join(map(str, cmd)))
    subprocess.run(cmd, cwd=cwd, check=True)

if TIMESERIES_ROOT.exists() and (TIMESERIES_ROOT / '.git').exists():
    print(f'Existing repository: {TIMESERIES_ROOT}')
else:
    run(['git','clone','--filter=blob:none','--sparse',REPO,str(TIMESERIES_ROOT)])

run(['git','sparse-checkout','set',
     'time series data/caltech/California_Garage_01',
     'time series data/caltech/California_Garage_02',
     'time series data/caltech/LIGO_01',
     'time series data/caltech/N_Wilson_Garage_01',
     'time series data/caltech/S_Wilson_Garage_01',
     'time series data/jpl/Arroyo_Garage_01'], cwd=TIMESERIES_ROOT)
print('ACN static time-series data is ready at:', TIMESERIES_ROOT)

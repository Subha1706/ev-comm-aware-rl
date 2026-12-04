import os, json, numpy as np, pandas as pd, torch
from config import Config, DATA_PATHS
from preprocess import load_combined
from env import EVCommEnv
from td3 import TD3Agent, ReplayBuffer
from gru_td3 import GRUTD3Agent, SequenceReplay

def make_data(cfg):
    df = load_combined(DATA_PATHS['caltech'], DATA_PATHS['jpl'])
    if cfg.dataset_site in ('caltech', 'jpl'):
        df = df[df.site_name == cfg.dataset_site].reset_index(drop=True)
    if cfg.timeseries_required:
        from acn_timeseries import ACNTimeSeriesStore
        store = ACNTimeSeriesStore(cfg.timeseries_root)
        mask = df['sessionID'].astype(str).map(store.has)
        coverage = float(mask.mean()) if len(mask) else 0.0
        print(f'ACN time-series coverage for {cfg.dataset_site}: {coverage*100:.2f}% ({mask.sum()}/{len(mask)})')
        if coverage < 0.95:
            raise RuntimeError('Less than 95% of selected sessions have matching ACN time-series files. Check ACN-Data-Static layout/version.')
    return df

def _episode_metrics(info_acc, reward, ep):
    return {'episode': ep, 'reward': reward, **info_acc}

def train_feedforward(cfg, delay, loss, comm_features=False, seed=42, dynamic=False, save_checkpoint=None):
    df = make_data(cfg)
    env = EVCommEnv(df, cfg, seed=seed, comm_delay_ms=delay, packet_loss=loss,
                    use_comm_features=comm_features, dynamic_comm=dynamic)
    agent = TD3Agent(env.obs_dim, env.action_space.shape[0], cfg, seed=seed)
    buf = ReplayBuffer(env.obs_dim, env.action_space.shape[0], cfg.replay_size, seed)
    rows = []
    nsteps = int(cfg.episode_hours * 60 / cfg.control_minutes)
    for ep in range(cfg.episodes):
        s, _ = env.reset(seed=seed + ep)
        ep_r = 0.0; info_acc = {}
        for _ in range(nsteps):
            a = agent.act(s, cfg.exploration_noise)
            ns, r, term, trunc, info = env.step(a)
            buf.add(s, a, r, ns, float(term or trunc))
            s = ns; ep_r += r; info_acc = info
            if buf.size >= cfg.batch_size:
                agent.train_step(buf, cfg.batch_size)
            if term or trunc: break
        rows.append(_episode_metrics(info_acc, ep_r, ep))
    if save_checkpoint:
        os.makedirs(os.path.dirname(save_checkpoint), exist_ok=True)
        torch.save({'model_type':'td3','state_dim':env.obs_dim,'action_dim':env.action_space.shape[0],
                    'cfg':cfg.__dict__,'actor':agent.actor.state_dict(),
                    'c1':agent.c1.state_dict(),'c2':agent.c2.state_dict()}, save_checkpoint)
    return pd.DataFrame(rows), agent

def train_recurrent(cfg, delay, loss, comm_features=True, seed=42, dynamic=False, save_checkpoint=None):
    df = make_data(cfg)
    env = EVCommEnv(df, cfg, seed=seed, comm_delay_ms=delay, packet_loss=loss,
                    use_comm_features=comm_features, dynamic_comm=dynamic)
    agent = GRUTD3Agent(env.obs_dim, env.action_space.shape[0], cfg, seed=seed)
    buf = SequenceReplay(cfg.history_len, env.obs_dim, env.action_space.shape[0], cfg.replay_size, seed)
    rows = []
    nsteps = int(cfg.episode_hours * 60 / cfg.control_minutes)
    for ep in range(cfg.episodes):
        s, _ = env.reset(seed=seed + ep)
        hist = [s.copy() for _ in range(cfg.history_len)]
        ep_r = 0.0; info_acc = {}
        for _ in range(nsteps):
            seq = np.stack(hist)
            a = agent.act(seq, cfg.exploration_noise)
            ns, r, term, trunc, info = env.step(a)
            nhist = hist[1:] + [ns.copy()]
            buf.add(seq, a, r, np.stack(nhist), float(term or trunc))
            hist = nhist; ep_r += r; info_acc = info
            if buf.size >= cfg.batch_size:
                agent.train_step(buf, cfg.batch_size)
            if term or trunc: break
        rows.append(_episode_metrics(info_acc, ep_r, ep))
    if save_checkpoint:
        os.makedirs(os.path.dirname(save_checkpoint), exist_ok=True)
        torch.save({'model_type':'gru_td3','state_dim':env.obs_dim,'action_dim':env.action_space.shape[0],
                    'cfg':cfg.__dict__,'actor':agent.actor.state_dict(),
                    'c1':agent.c1.state_dict(),'c2':agent.c2.state_dict()}, save_checkpoint)
    return pd.DataFrame(rows), agent

def evaluate_feedforward(cfg, checkpoint, delay, loss, comm_features=False, seed=1234, episodes=20):
    df = make_data(cfg)
    env = EVCommEnv(df, cfg, seed=seed, comm_delay_ms=delay, packet_loss=loss, use_comm_features=comm_features)
    ck = torch.load(checkpoint, map_location='cpu')
    agent = TD3Agent(env.obs_dim, env.action_space.shape[0], cfg, seed=seed)
    agent.actor.load_state_dict(ck['actor']); agent.c1.load_state_dict(ck['c1']); agent.c2.load_state_dict(ck['c2'])
    return _evaluate(env, agent, recurrent=False, seed=seed, episodes=episodes)

def evaluate_recurrent(cfg, checkpoint, delay, loss, comm_features=True, seed=1234, episodes=20):
    df = make_data(cfg)
    env = EVCommEnv(df, cfg, seed=seed, comm_delay_ms=delay, packet_loss=loss, use_comm_features=comm_features)
    ck = torch.load(checkpoint, map_location='cpu')
    agent = GRUTD3Agent(env.obs_dim, env.action_space.shape[0], cfg, seed=seed)
    agent.actor.load_state_dict(ck['actor']); agent.c1.load_state_dict(ck['c1']); agent.c2.load_state_dict(ck['c2'])
    return _evaluate(env, agent, recurrent=True, seed=seed, episodes=episodes)

def _evaluate(env, agent, recurrent=False, seed=1234, episodes=20):
    rows=[]
    nsteps=int(env.cfg.episode_hours*60/env.cfg.control_minutes)
    for ep in range(episodes):
        s,_=env.reset(seed=seed+ep); total=0.0
        hist=[s.copy() for _ in range(env.cfg.history_len)]
        info_acc={}
        for _ in range(nsteps):
            if recurrent:
                a=agent.act(np.stack(hist), noise=0.0)
            else:
                a=agent.act(s, noise=0.0)
            ns,r,term,trunc,info=env.step(a); total+=r; info_acc=info
            if recurrent: hist=hist[1:]+[ns.copy()]
            s=ns
            if term or trunc: break
        rows.append({'episode':ep,'reward':total,**info_acc})
    return pd.DataFrame(rows)

def save_results(df,path):
    os.makedirs(os.path.dirname(path),exist_ok=True)
    df.to_csv(path,index=False)

def summarize(df, model, seed):
    metrics=['reward','cost','unmet_energy','queue','energy_delivered','charging_completion_rate',
             'aoi_mean','aoi_p95','pdr_mean','v_min','line_loading_max','transformer_loading_max','grid_losses_mw']
    out={'model':model,'seed':seed}
    for m in metrics:
        if m in df: out[m+'_mean']=float(df[m].mean()); out[m+'_std']=float(df[m].std(ddof=1))
    return out

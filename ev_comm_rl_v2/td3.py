import copy, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class ReplayBuffer:
    def __init__(self, state_dim, action_dim, max_size=100000, seed=42):
        self.max_size=max_size
        self.ptr=0; self.size=0
        self.s=np.zeros((max_size,state_dim),np.float32)
        self.a=np.zeros((max_size,action_dim),np.float32)
        self.r=np.zeros((max_size,1),np.float32)
        self.ns=np.zeros((max_size,state_dim),np.float32)
        self.d=np.zeros((max_size,1),np.float32)
        self.rng=np.random.default_rng(seed)
    def add(self,s,a,r,ns,d):
        i=self.ptr%self.max_size
        self.s[i]=s; self.a[i]=a; self.r[i]=r; self.ns[i]=ns; self.d[i]=d
        self.ptr+=1; self.size=min(self.size+1,self.max_size)
    def sample(self,batch):
        idx=self.rng.integers(0,self.size,size=batch)
        return [torch.tensor(x[idx]) for x in (self.s,self.a,self.r,self.ns,self.d)]

class Actor(nn.Module):
    def __init__(self,s_dim,a_dim):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(s_dim,256),nn.ReLU(),nn.Linear(256,256),nn.ReLU(),nn.Linear(256,a_dim),nn.Sigmoid())
    def forward(self,s): return self.net(s)

class Critic(nn.Module):
    def __init__(self,s_dim,a_dim):
        super().__init__()
        self.q=nn.Sequential(nn.Linear(s_dim+a_dim,256),nn.ReLU(),nn.Linear(256,256),nn.ReLU(),nn.Linear(256,1))
    def forward(self,s,a): return self.q(torch.cat([s,a],-1))

class TD3Agent:
    def __init__(self,state_dim,action_dim,cfg,seed=42,device=None):
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        self.device=device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.actor=Actor(state_dim,action_dim).to(self.device)
        self.actor_t=copy.deepcopy(self.actor)
        self.c1=Critic(state_dim,action_dim).to(self.device)
        self.c2=Critic(state_dim,action_dim).to(self.device)
        self.c1_t=copy.deepcopy(self.c1); self.c2_t=copy.deepcopy(self.c2)
        self.ao=torch.optim.Adam(self.actor.parameters(),lr=cfg.actor_lr)
        self.c1o=torch.optim.Adam(self.c1.parameters(),lr=cfg.critic_lr)
        self.c2o=torch.optim.Adam(self.c2.parameters(),lr=cfg.critic_lr)
        self.gamma=cfg.gamma; self.tau=cfg.tau
        self.policy_noise=cfg.policy_noise; self.noise_clip=cfg.noise_clip
        self.policy_delay=cfg.policy_delay; self.total_it=0
    def act(self,s,noise=0.0):
        s=torch.tensor(s,dtype=torch.float32,device=self.device).unsqueeze(0)
        with torch.no_grad(): a=self.actor(s).cpu().numpy()[0]
        if noise: a=np.clip(a+np.random.normal(0,noise,a.shape),0,1)
        return a.astype(np.float32)
    def train_step(self,buf,batch):
        self.total_it+=1
        s,a,r,ns,d=[x.to(self.device) for x in buf.sample(batch)]
        with torch.no_grad():
            noise=torch.clamp(torch.randn_like(a)*self.policy_noise,-self.noise_clip,self.noise_clip)
            na=torch.clamp(self.actor_t(ns)+noise,0,1)
            y=r+(1-d)*self.gamma*torch.minimum(self.c1_t(ns,na),self.c2_t(ns,na))
        l1=F.mse_loss(self.c1(s,a),y); l2=F.mse_loss(self.c2(s,a),y)
        self.c1o.zero_grad(); l1.backward(); self.c1o.step()
        self.c2o.zero_grad(); l2.backward(); self.c2o.step()
        actor_loss=None
        if self.total_it%self.policy_delay==0:
            actor_loss=-self.c1(s,self.actor(s)).mean()
            self.ao.zero_grad(); actor_loss.backward(); self.ao.step()
            for p,tp in zip(self.actor.parameters(),self.actor_t.parameters()): tp.data.mul_(1-self.tau).add_(self.tau*p.data)
            for p,tp in zip(self.c1.parameters(),self.c1_t.parameters()): tp.data.mul_(1-self.tau).add_(self.tau*p.data)
            for p,tp in zip(self.c2.parameters(),self.c2_t.parameters()): tp.data.mul_(1-self.tau).add_(self.tau*p.data)
        return float(l1.item()), float(l2.item()), None if actor_loss is None else float(actor_loss.item())

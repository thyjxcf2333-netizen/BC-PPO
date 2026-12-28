"""Event critic and shared-size actor. Padded rows never participate in a pool."""
from dataclasses import dataclass
from itertools import chain
import numpy as np
import torch
from torch import nn

from coupling.features import BASE, RESOURCE, GLOBAL, SLOT, PRED, VARIANTS, View, slots
from coupling.predictor import Predictor
from environment.scheduler_env import SchedulingEnv
from experiments.scenarios import generate, stream


@dataclass(slots=True)
class Record:
    ids: tuple
    tasks: tuple
    resources: tuple
    context: tuple
    steps: list
    old_logp: float = 0.

    @classmethod
    def capture(cls, view):
        keys = tuple(chain.from_iterable(view.ready.values()))
        return cls(keys, tuple(view.row(k) for k in keys),
                   tuple(view.resources.values()), view.global_row, [])


def fit_stats(cfg):
    """One shared frozen calibration using training episodes and FIFO decisions."""
    groups = {k: [] for k in ("tasks","resources","context","slot","pred")}
    predictor = Predictor()
    for i in range(cfg["normalization_episodes"]):
        _, scenario = generate(i, **cfg["scenario"])
        env = SchedulingEnv()
        obs = env.reset(scenario=scenario)
        while True:
            v = View(obs)
            rec = Record.capture(v)
            groups["tasks"].extend(rec.tasks)
            groups["resources"].extend(rec.resources)
            groups["context"].append(rec.context)
            actions = []
            for s in slots(v, "BC", predictor, actions):
                if not s.forced:
                    groups["slot"].append(s.state)
                    groups["pred"].extend(row for row in s.prediction if row[-1])
                    s.choice = min((j for j,b in enumerate(s.mask) if b),
                                   key=lambda j: (v.tasks[s.ids[j]].ready,s.ids[j]))
            obs, _, done, cut, _ = env.step(actions)
            if cut:
                raise RuntimeError("calibration truncated")
            if done:
                break
    stats = {}
    for key,rows in groups.items():
        if not rows:
            raise ValueError(f"empty calibration group {key}")
        data = np.asarray(rows,dtype=float)
        mean, sd = data.mean(0), data.std(0)
        sd[sd<1e-6] = 1.
        if key == "pred":
            mean[-1],sd[-1] = 0,1
        stats[key] = (mean.tolist(),sd.tolist())
    return stats


def mlp(*dims, output=False):
    layers = []
    for a,b in zip(dims,dims[1:]):
        layers.extend((nn.Linear(a,b),nn.ReLU()))
    return nn.Sequential(*(layers[:-1] if output else layers))


def pool(x, mask):
    mask = mask.unsqueeze(-1)
    mean = x.masked_fill(~mask,0.).sum(1)/mask.sum(1).clamp_min(1)
    high = x.masked_fill(~mask,-torch.inf).amax(1)
    return torch.cat((mean, high.masked_fill(~mask.any(1),0.)),dim=1)


def pool_tasks(net, x, valid):
    # Encode only real nodes of this type. Empty sets have exactly zero features.
    rows,cols = valid.nonzero(as_tuple=True)
    h = net(x[rows,cols])
    zero = x.new_zeros((len(x),128))
    mean = zero.index_add(0,rows,h)/valid.sum(1,keepdim=True).clamp_min(1)
    maximum = zero.scatter_reduce(0,rows[:,None].expand_as(h),h,"amax",include_self=False)
    return torch.cat((mean,maximum),1)


def padded(rows, width):
    n = max(1,max(map(len,rows)))
    a = np.zeros((len(rows),n,width),dtype=np.float32)
    mask = np.zeros(a.shape[:2],bool)
    for i,row in enumerate(rows):
        if row:
            a[i,:len(row)] = row
            mask[i,:len(row)] = True
    return torch.from_numpy(a),torch.from_numpy(mask)


def batch(records):
    x,mask = padded([r.tasks for r in records],len(BASE))
    res,rmask = padded([r.resources for r in records],len(RESOURCE))
    context = torch.tensor([r.context for r in records],dtype=torch.float32)
    rows = [(i,s) for i,r in enumerate(records) for s in r.steps if not s.forced]
    actor = None
    if rows:
        n = max(len(s.ids) for _,s in rows)
        idx = np.zeros((len(rows),n),np.int64)
        pred = np.zeros((len(rows),n,len(PRED)),np.float32)
        legal = np.zeros((len(rows),n),bool)
        for j,(i,s) in enumerate(rows):
            width = len(s.ids)
            idx[j,:width] = [records[i].ids.index(k) for k in s.ids]
            legal[j,:width] = s.mask
            if s.prediction:
                pred[j,:width] = s.prediction
        actor = (torch.tensor([i for i,s in rows]),torch.tensor([s.resource for i,s in rows]),
                 torch.tensor([s.state for i,s in rows],dtype=torch.float32),
                 torch.from_numpy(idx),torch.from_numpy(pred),torch.from_numpy(legal),
                 torch.tensor([s.choice for i,s in rows]))
    return (x,mask,res,rmask,context),actor


class Policy(nn.Module):
    def __init__(self, mode, cfg, stats=None, errors="results/predictor-failures"):
        super().__init__()
        if mode not in VARIANTS:
            raise ValueError(mode)
        self.mode = mode
        self.predictor = Predictor(errors)
        condition = cfg["scenario"]["condition"]
        torch.manual_seed(int(stream("train",condition,0,5).integers(2**31)))
        self.rng = stream("train",condition,0,6)
        self.p = mlp(len(BASE)+4,128,128)
        self.c = mlp(len(BASE)+4,128,128)
        self.resource = mlp(len(RESOURCE),64,128)
        self.global_net = mlp(3*256+len(GLOBAL),256,128)
        self.actor = mlp(3*128+len(SLOT),128,64,1,output=True)
        self.critic = mlp(128,64,1,output=True)
        for k,fields in zip(("tasks","resources","context","slot","pred"),
                            (BASE,RESOURCE,GLOBAL,SLOT,PRED)):
            defaults = ([0.]*len(fields),[1.]*len(fields))
            self.register_buffer(k+"_stats", torch.tensor((stats or {}).get(k,defaults),
                                                          dtype=torch.float32))

    @staticmethod
    def normalize(x,stats):
        return (x-stats[0])/stats[1]

    def predictions(self, raw):
        if self.mode == "Independent":
            return torch.zeros_like(raw)
        y = self.normalize(raw,self.pred_stats)
        if self.mode == "Lookahead":
            y[...,:2] = 0.
        return y.masked_fill(raw[...,3:4]==0,0.)

    def encode(self, inputs):
        x,mask,res,rmask,context = inputs
        comp = x[...,0].bool()
        x = self.normalize(x,self.tasks_stats)
        z = torch.nn.functional.pad(x,(0,4))
        # Both task pools have zero prediction channels even in BC.
        p = pool_tasks(self.p,z,mask & ~comp)
        c = pool_tasks(self.c,z,mask & comp)
        r = self.resource(self.normalize(res,self.resources_stats))
        g = self.global_net(torch.cat((p,c,pool(r,rmask),
                                       self.normalize(context,self.context_stats)),dim=1))
        return x,r,g

    def logits(self, encoded, actor):
        x,r,g = encoded
        events,resources,state,idx,pred,legal,_ = actor
        task = x[events[:,None],idx]
        full = torch.cat((task,self.predictions(pred)),dim=-1)
        # Recover type from the normalized bit using its calibrated midpoint.
        compute = task[...,0:1] > (.5-self.tasks_stats[0,0])/self.tasks_stats[1,0]
        h = torch.where(compute,self.c(full),self.p(full))
        shared = torch.cat((r[events,resources],g[events],self.normalize(state,self.slot_stats)),1)
        a = torch.cat((h,shared[:,None,:].expand(-1,h.size(1),-1)),dim=2)
        return self.actor(a).squeeze(-1).masked_fill(~legal,-torch.inf)

    def forward(self, packed):
        base,actor = packed
        encoded = self.encode(base)
        values = self.critic(encoded[-1]).squeeze(1)
        lp,ent = torch.zeros_like(values),torch.zeros_like(values)
        valid = torch.zeros_like(values,dtype=torch.bool)
        if actor is not None:
            events, *_, legal, selected = actor
            logp = self.logits(encoded,actor).log_softmax(1)
            lp.index_add_(0,events,logp.gather(1,selected[:,None]).squeeze(1))
            ent.index_add_(0,events,-(logp.exp()*logp.masked_fill(~legal,0.)).sum(1))
            valid[events] = True
        return values,lp,ent,valid

    @torch.no_grad()
    def act(self, obs, greedy=False):
        # Forced events skip neural scoring. Values are batched later.
        if greedy and all(r.free == 0 or r.ready_count <= r.free for r in obs.resources):
            from environment.observation import Action, State
            ready = sorted((t for t in obs.tasks if t.state == State.READY),key=lambda t:t.id)
            return tuple(Action(r.id,t.id) for r in obs.resources if r.free
                         for t in ready if t.resource == r.id), None
        view = View(obs)
        rec = Record.capture(view)
        actions = []
        encoded = None
        actions_log = []
        for s in slots(view,self.mode,self.predictor,actions):
            if not s.forced:
                rec.steps = [s]
                base,actor = batch([rec])
                if encoded is None:
                    encoded = self.encode(base)
                lp = self.logits(encoded,actor).log_softmax(1)[0].numpy()
                if not np.isfinite(lp[list(s.mask)]).all():
                    raise FloatingPointError("non-finite policy")
                if greedy:
                    s.choice = int(lp.argmax())
                else:
                    cumulative = np.cumsum(np.exp(lp,dtype=np.float64))
                    s.choice = int(cumulative.searchsorted(self.rng.random()*cumulative[-1],side="right"))
                rec.old_logp += float(lp[s.choice])
            actions_log.append(s)
        rec.steps = actions_log
        return tuple(actions), rec

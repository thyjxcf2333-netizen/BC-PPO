"""PPO updates over decision events, including value-only forced events."""
import numpy as np
import torch

from models.policy import Record, batch
from coupling.features import View
from experiments.scenarios import stream


def gae(rewards, values, next_values, terminated, truncated, gamma=1., gae_lambda=.95):
    result = np.empty(len(rewards), dtype=np.float32)
    acc = 0.
    for i in reversed(range(len(rewards))):
        bootstrap = 0. if terminated[i] else next_values[i]
        delta = rewards[i]+gamma*bootstrap-values[i]
        acc = delta if terminated[i] or truncated[i] else delta+gamma*gae_lambda*acc
        result[i] = acc
    return result


def subset(packed, indices):
    base, actor = packed
    if actor is not None:
        local = torch.full((len(base[0]),),-1,dtype=torch.long)
        local[indices] = torch.arange(len(indices))
        parents = local[actor[0]]
        keep = parents >= 0
        actor = (parents[keep],*(x[keep] for x in actor[1:])) if keep.any() else None
    return tuple(x.index_select(0,indices) for x in base),actor


def objective(result, old, adv, target, p):
    values, logp, ent, mask = result
    ratio = torch.exp(logp-old)
    clip = ratio.clamp(1-p["clip"],1+p["clip"])
    policy = -torch.minimum(ratio*adv,clip*adv)[mask].sum()/mask.sum().clamp_min(1)
    entropy = ent[mask].sum()/mask.sum().clamp_min(1)
    mse = (values-target).square().mean()
    loss = policy+p["value"]*mse-p["entropy"]*entropy
    return loss, torch.stack((policy,mse,entropy)).detach()


class PPO:
    def __init__(self, model, cfg):
        self.model = model
        self.p = cfg["ppo"]
        self.shuffle = stream("train",cfg["scenario"]["condition"],0,7)
        self.optimizer = torch.optim.Adam(model.parameters(), lr=self.p["lr"])

    @torch.no_grad()
    def prepare(self, records, rewards, ends, last):
        packed = batch(records)
        # Bound activation memory during collection.
        outputs = [self.model(subset(packed,idx))
                   for idx in torch.arange(len(records)).split(self.p["minibatch"])]
        v, replay, _, valid = [torch.cat(x) for x in zip(*outputs)]
        old = torch.tensor([r.old_logp for r in records])
        err = float((old-replay).abs().max())
        if err > 1e-4 or not torch.isfinite(replay).all():
            raise ArithmeticError(f"log probability replay error {err}")
        final = 0. if ends[-1] else self.model(batch([Record.capture(View(last))]))[0].item()
        ahead = v[1:].tolist()+[final]
        a = torch.from_numpy(gae(rewards,v.tolist(),ahead,ends,[False]*len(ends),
                                 self.p["gamma"],self.p["gae_lambda"]))
        target = a+v
        chosen = a[valid]
        if chosen.numel():
            a[valid] = (chosen-chosen.mean())/(chosen.std(unbiased=False)+1e-8)
        a[~valid] = 0
        return packed, old, a, target, err, int(valid.sum())

    def update(self, records, rewards, ends, last):
        packed, old, adv, target, err, active = self.prepare(records,rewards,ends,last)
        history = []
        for _ in range(self.p["epochs"]):
            order = torch.from_numpy(self.shuffle.permutation(len(records)))
            for ids in order.split(self.p["minibatch"]):
                result = self.model(subset(packed,ids))
                loss, parts = objective(result,old[ids],adv[ids],target[ids],self.p)
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(self.model.parameters(),self.p["grad_norm"],
                                                      error_if_nonfinite=True)
                self.optimizer.step()
                history.append([*parts.tolist(),grad.item()])
        if not np.isfinite(history).all():
            raise FloatingPointError("invalid losses")
        return dict(zip(("actor_loss","value_mse","entropy","grad_norm"),
                        np.mean(history,axis=0).tolist()), replay_error=err, actor_events=active)

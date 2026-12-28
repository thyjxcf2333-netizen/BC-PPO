"""V2 development runs only. Local checkpoints contain trusted Python simulator state."""
import argparse
import json
import platform
from pathlib import Path
from time import perf_counter
import traceback

import numpy as np
import torch

from algorithms.ppo import PPO
from coupling.features import VARIANTS
from environment.scheduler_env import SchedulingEnv
from experiments.common import append, cases, code_hash, evaluate, head, write_json
from experiments.scenarios import config, digest, generate
from models.policy import Policy, fit_stats


class Trainer:
    def __init__(self,cfg,mode,out,stats):
        self.cfg,self.out = cfg,out
        self.model = Policy(mode,cfg,stats,out/"failures")
        self.ppo = PPO(self.model,cfg)
        self.events = self.episode = self.updates = 0
        self.env = self.obs = None
        self.best = float("inf")
        self.best_event = 0
        self.episode_reward = 0.
        self.next_validation = cfg["validation_interval"]
        self.code = code_hash()

    def collect(self,count):
        records, rewards, ends = [], [], []
        for _ in range(count):
            if self.env is None:
                self.env = SchedulingEnv()
                self.topology, s = generate(self.episode, **self.cfg["scenario"])
                self.instance_hash = digest(s)
                self.obs = self.env.reset(scenario=s)
                self.episode_reward = 0.
            actions, record = self.model.act(self.obs)
            self.obs,r,done,cut,info = self.env.step(actions)
            if cut:
                raise RuntimeError("training truncated")
            records.append(record)
            rewards.append(r)
            ends.append(done)
            self.events += 1
            self.episode_reward += r
            if done:
                m = self.env.get_metrics()
                if not np.isclose(self.episode_reward-info["pre_decision_cost"],-m["total_flow"]):
                    raise ArithmeticError("reward identity")
                append(self.out/"episodes.csv",dict(episode=self.episode,events=self.events,
                       topology=self.topology,sha256=self.instance_hash,mft=m["mft"],
                       reward=self.episode_reward,status="ok"))
                self.episode += 1
                self.env = self.obs = None
        return records,rewards,ends,self.obs

    def save(self,name):
        keys = ("events","episode","env","best","best_event","next_validation","episode_reward",
                "updates","topology","instance_hash")
        data = dict(mode=self.model.mode,config=self.cfg,code=self.code,
                    state={k:getattr(self,k) for k in keys},model=self.model.state_dict(),
                    optimizer=self.ppo.optimizer.state_dict(),torch_rng=torch.get_rng_state(),
                    action_rng=self.model.rng.bit_generator.state,
                    shuffle_rng=self.ppo.shuffle.bit_generator.state,
                    offsets={p.name:p.stat().st_size for p in self.out.glob("*.csv")})
        tmp = self.out/(name+".partial")
        torch.save(data,tmp)
        tmp.replace(self.out/(name+".pt"))

    def restore(self,path):
        data = torch.load(path,map_location="cpu",weights_only=False)
        if (self.cfg,self.model.mode,self.code) != (data["config"],data["mode"],data["code"]):
            raise ValueError("checkpoint mismatch")
        self.model.load_state_dict(data["model"])
        self.ppo.optimizer.load_state_dict(data["optimizer"])
        torch.set_rng_state(data["torch_rng"])
        self.model.rng.bit_generator.state = data["action_rng"]
        self.ppo.shuffle.bit_generator.state = data["shuffle_rng"]
        self.__dict__.update(data["state"])
        self.obs = self.env.get_observation() if self.env else None
        for f in self.out.glob("*.csv"):
            n = data["offsets"].get(f.name,0)
            if f.stat().st_size < n:
                raise ValueError("incomplete log")
            if f.stat().st_size > n:
                # Preserve interrupted rows separately before replaying them.
                (self.out/f"{f.name}.{perf_counter()}.interrupted").write_bytes(f.read_bytes()[n:])
                if n:
                    with f.open("rb+") as handle:
                        handle.truncate(n)
                else:
                    f.rename(f.with_suffix(f".{perf_counter()}.old"))

    def run(self,smoke):
        cfg = self.cfg
        budget = cfg["smoke_events" if smoke else "dev_events"]
        validation = list(cases(cfg,"validation",1 if smoke else cfg["validation_per_topology"]))
        start = perf_counter()
        while self.events < budget:
            t = perf_counter()
            pred = self.model.predictor
            branches,elapsed = pred.branches,pred.elapsed_ns
            count = min(cfg["ppo"]["rollout"],budget-self.events)
            rollout = self.collect(count)
            sample = perf_counter()-t
            metrics = self.ppo.update(*rollout)
            self.updates += 1
            row = dict(events=self.events,episodes=self.episode,steps=count,**metrics,
                       sampling_s=sample,update_s=perf_counter()-t-sample,
                       forecasts=pred.branches-branches,prediction_s=(pred.elapsed_ns-elapsed)/1e9)
            validating = self.events >= self.next_validation or self.events == budget
            row["validation_mft"] = ""
            if validating:
                score = evaluate(self.model,validation,self.out/"validation.csv",self.events)
                row["validation_mft"] = score
                self.next_validation += cfg["validation_interval"]
                if score < self.best:
                    self.best,self.best_event = score,self.events
            append(self.out/"training.csv",row)
            if validating and self.best_event == self.events:
                self.save("best")
            if validating or self.updates%10 == 0 or self.updates == 1:
                self.save("latest")
            print(self.model.mode,self.events,self.episode,round(perf_counter()-start,2),
                  round(sample,3),round(row["update_s"],3),row["validation_mft"],flush=True)
        self.save("final")
        write_json(self.out/"completed.json",dict(status="ok",events=self.events,
                   episodes=self.episode,best_event=self.best_event,validation_mft=self.best))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",default="configs/v2/dev.yaml")
    parser.add_argument("--mode",choices=VARIANTS,required=True)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    cfg = config(args.config)
    torch.set_num_threads(cfg["threads"])
    out = args.output/args.mode
    out.mkdir(exist_ok=True,parents=True)
    manifest = out/"manifest.json"
    if manifest.exists() and not args.resume:
        parser.error("existing run, use a new output directory or --resume")
    if args.resume and json.loads(manifest.read_text())["smoke"] != args.smoke:
        parser.error("cannot resume smoke as development training")
    try:
        model = Trainer(cfg,args.mode,out,None if args.resume else fit_stats(cfg))
        if args.resume:
            model.restore(out/"latest.pt")
        else:
            write_json(manifest,dict(mode=args.mode,config=cfg,smoke=args.smoke,
                       parameters=sum(p.numel() for p in model.model.parameters()),
                       torch=torch.__version__,numpy=np.__version__,python=platform.python_version(),
                       code=model.code,commit=head(),device="cpu",synthetic=True))
        model.run(args.smoke)
    except Exception:
        with (out/"failures.txt").open("a",encoding="utf8") as f:
            traceback.print_exc(file=f)
        raise


if __name__ == "__main__":
    main()

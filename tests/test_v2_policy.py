import math
import numpy as np
import pytest
import torch

from algorithms.ppo import gae,objective
from baselines.rules import Rule,RULES
from coupling.features import VARIANTS,View
from environment.entities import Scenario,EdgeDevice,Order,Task,ProductionMachine
from environment.generator import s00
from environment.scheduler_env import SchedulingEnv
from evaluate import ccg, summarize
from experiments.scenarios import config, TOPOLOGIES
from experiments.common import play
from models.policy import Policy,Record,batch,pool
from train import Trainer

torch.set_num_threads(1)


def multi(n=4):
    resources = [ProductionMachine("M"),EdgeDevice("E",2)]
    orders = [Order(str(i),0,[Task(f"p{i}","M",1),Task(f"c{i}","E",2)]) for i in range(n)]
    return Scenario(resources,orders)


@pytest.mark.parametrize("mode",VARIANTS)
def test_replay_slots_and_forced(mode):
    model = Policy(mode,config())
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
    actions,r = model.act(SchedulingEnv().reset(scenario=multi()))
    assert len(set(actions)) == 3
    assert [sum(s.mask) for s in r.steps] == [4,4,3]
    assert not r.steps[2].mask[r.steps[1].choice]
    assert model.predictor.branches == (0 if mode=="Independent" else 11)
    n = model.predictor.branches
    _,forced = model.act(SchedulingEnv().reset(scenario=multi(1)))
    assert forced.old_logp == 0 and n == model.predictor.branches
    assert r.old_logp == pytest.approx(-math.log(4*4*3))
    v,lp,ent,valid = model(batch([forced,r]))
    assert valid.tolist() == [False,True]
    assert lp.tolist() == pytest.approx([0,r.old_logp])
    assert ent.tolist() == pytest.approx([0,-r.old_logp])
    assert model.predictor.branches == n and torch.isfinite(v).all()


def test_mask_and_critic_information():
    cfg = config()
    models = [Policy(mode,cfg) for mode in VARIANTS]
    obs = SchedulingEnv().reset(scenario=multi())
    _,rec = models[-1].act(obs)
    packed = batch([rec])
    assert len({sum(p.numel() for p in m.parameters()) for m in models}) == 1
    assert len({m(packed)[0].item() for m in models}) == 1
    for model,expected in zip(models,([0,0,0,0],[0,0,3,1],[1,2,3,1])):
        assert model.predictions(torch.tensor([[1.,2.,3.,1.]])).tolist() == [expected]
        assert model.predictions(torch.tensor([[1.,2.,3.,0.]])).count_nonzero()==0
    x = torch.randn(2,3,128)
    assert not pool(x,torch.zeros(2,3,dtype=torch.bool)).any()
    empty = Record((),(),(),(0.,)*9,[])
    v,lp,ent,mask = models[0](batch([empty]))
    assert torch.isfinite(v).all() and lp.item()==ent.item()==0 and not mask.item()


def test_gae_and_no_actor_loss():
    args = ([2.,4.,1.],[1.,2.,1.],[2.,50.,3.])
    assert gae(*args,[False,True,False],[False]*3,1,.5) == pytest.approx([4,2,3])
    assert gae(*args,[False]*3,[True,False,False],1,.5) == pytest.approx([3,53.5,3])
    model = Policy("BC",config())
    _,r = model.act(SchedulingEnv().reset(scenario=multi(1)))
    result = model(batch([r]))
    loss,parts = objective(result,torch.zeros(1),torch.ones(1),torch.ones(1),config()["ppo"])
    assert parts[0] == parts[2] == 0 and torch.isfinite(loss)


def test_resume_and_update(tmp_path):
    cfg = config()
    cfg["ppo"].update(epochs=2,minibatch=16)
    trainer = Trainer(cfg,"BC",tmp_path,None)
    before = [p.clone() for p in trainer.model.actor.parameters()]
    log = trainer.ppo.update(*trainer.collect(64))
    assert log["actor_events"] > 0
    assert all(np.isfinite(list(log.values())))
    assert any(not torch.equal(a,b) for a,b in zip(before,trainer.model.actor.parameters()))
    trainer.save("boundary")
    other = Trainer(cfg,"BC",tmp_path,None)
    other.restore(tmp_path/"boundary.pt")
    a,b = trainer.collect(32),other.collect(32)
    assert a==b
    assert trainer.ppo.update(*a)==other.ppo.update(*b)
    assert all(torch.equal(x,y) for x,y in zip(trainer.model.parameters(),other.model.parameters()))


def test_rules_and_ties():
    obs = SchedulingEnv().reset(scenario=s00())
    assert Rule("FIFO").act(obs)[0][0].task == "AP1"
    assert Rule("SPT").act(obs)[0][0].task == "AP1"
    assert Rule("CriticalPath").act(obs)[0][0].task == "BP1"
    assert Rule("MWKR").act(obs)[0][0].task == "BP1"
    assert play(Rule("FIFO"),s00()) == (6,17)
    for mode in RULES:
        assert play(Rule(mode),multi())[1] > 0


def test_negative_aggregate_ccg_and_pair_checks():
    assert ccg(10,12)==-20
    with pytest.raises(ValueError):
        ccg(0,1)
    rows = [dict(topology=t,instance=i,sha256=f"{t}{i}",status="ok",mode=m,mft=values[i])
            for m,values in zip(VARIANTS,([1,9],[1,8],[3,9]))
            for t in TOPOLOGIES for i in range(2)]
    cfg = config()
    means,changes = summarize(rows,cfg,2,VARIANTS)
    assert means[0]["mft"] == 5
    assert changes[0]["percent"] == -20
    assert changes[0]["lo"] < changes[0]["hi"] < 0
    with pytest.raises(ValueError):
        summarize(rows[:-1],cfg,2,VARIANTS)
    rows[-1]["sha256"]="different"
    with pytest.raises(ValueError):
        summarize(rows,cfg,2,VARIANTS)

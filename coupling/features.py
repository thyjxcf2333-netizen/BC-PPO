"""Immutable event inputs and ordered, virtual within-event decisions."""
from collections import defaultdict
from dataclasses import dataclass

from environment.observation import Action, State

VARIANTS = ("Independent", "Lookahead", "BC")
RESOURCE = ("compute", "capacity", "free", "running_sum", "running_max", "queue", "work")
BASE = ("compute", "mean", "cv", "wait", "age", "remaining_nodes", "critical_path",
        "successors") + tuple("bound_"+name for name in RESOURCE)
PRED = ("G_P", "G_C", "G_O", "valid")
GLOBAL = ("orders", "queue_p", "queue_c", "work_p", "work_c", "busy_p", "busy_c",
          "last_gap", "mean_gap")
SLOT = ("index", "free", "committed_work")


class View:
    def __init__(self, obs):
        self.obs = obs
        self.ready = defaultdict(list)
        self.tasks = {}
        self.work = defaultdict(float)
        self.count = defaultdict(int)
        self.children = defaultdict(list)
        self.resources = {}
        workloads = [0.,0.]
        queues = [0,0]
        busy = [0,0]
        capacity = [0,0]
        for r in obs.resources:
            c = int(r.kind == "C")
            self.resources[r.id] = (c, r.capacity, r.free, sum(r.running_remaining),
                                    max(r.running_remaining,default=0.), r.ready_count, r.ready_work)
            queues[c] += r.ready_count
            capacity[c] += r.capacity
            busy[c] += r.capacity-r.free
        for t in obs.tasks:
            if t.state == State.COMPLETED:
                continue
            self.tasks[t.id] = t
            self.work[t.order] += t.remaining
            self.count[t.order] += 1
            workloads[self.resources[t.resource][0]] += t.remaining
            for p in t.predecessors:
                self.children[p].append(t.id)
            if t.state == State.READY:
                self.ready[t.resource].append(t.id)
        for ids in self.ready.values():
            ids.sort()
        gaps = obs.observed_intervals
        self.global_row = (len(self.work), *queues, *workloads,
                           *(b/max(1,c) for b,c in zip(busy,capacity)),
                           gaps[-1] if gaps else 0., sum(gaps)/max(1,len(gaps)))
        self.paths = {}

    def path(self, k):
        if k not in self.paths:
            self.paths[k] = self.tasks[k].remaining + max(
                (self.path(j) for j in self.children[k]), default=0.)
        return self.paths[k]

    def row(self, k):
        t = self.tasks[k]
        res = self.resources[t.resource]
        return (res[0], t.mean, t.cv, self.obs.time-t.ready, self.obs.time-t.arrival,
                self.count[t.order], self.path(k), len(self.children[k]), *res)


@dataclass(slots=True)
class Slot:
    resource: int
    ids: tuple
    mask: tuple
    state: tuple
    prediction: tuple
    choice: int = -1
    forced: bool = False


def slots(view, variant, predictor, choices):
    """The caller selects a legal index and resumes this generator."""
    for ri, r in enumerate(view.obs.resources):
        ids = tuple(view.ready.get(r.id, ()))
        available = [True]*len(ids)
        work = 0.
        for j in range(min(len(ids),r.free)):
            forced = len(ids)-j <= r.free-j
            cols = ()
            if not forced and variant != "Independent":
                table = predictor.predict(view.obs, r.id, choices)
                cols = tuple((*table[k].g,table[k].valid) if ok else (0.,)*4
                             for k,ok in zip(ids,available))
            slot = Slot(ri, ids, tuple(available), (j,r.free-j,work), cols, forced=forced)
            if forced:
                slot.choice = j
            yield slot
            if slot.choice < 0 or not available[slot.choice]:
                raise ValueError("missing or illegal choice")
            available[slot.choice] = False
            task = ids[slot.choice]
            choices.append(Action(r.id,task))
            work += view.tasks[task].mean

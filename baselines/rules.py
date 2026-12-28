from coupling.features import View, slots
from coupling.predictor import Predictor

RULES = ("FIFO", "SPT", "MWKR", "CriticalPath", "GreedyQO")


class Rule:
    def __init__(self, mode, errors="results/predictor-failures"):
        if mode not in RULES:
            raise ValueError(mode)
        self.mode = mode
        self.predictor = Predictor(errors)

    def act(self, obs, greedy=True):
        view = View(obs)
        actions = []
        for s in slots(view, "Independent", None, actions):
            if s.forced:
                continue
            forecasts = None
            if self.mode == "GreedyQO":
                rid = obs.resources[s.resource].id
                forecasts = self.predictor.predict(obs,rid,actions)

            def rank(i):
                task = view.tasks[s.ids[i]]
                if self.mode == "SPT":
                    score = task.mean
                elif self.mode == "MWKR":
                    score = -view.work[task.order]
                elif self.mode == "CriticalPath":
                    score = -view.path(task.id)
                elif self.mode == "GreedyQO":
                    score = forecasts[task.id].q[2]
                else:
                    score = 0.
                return score, task.ready, task.id

            s.choice = min((i for i,ok in enumerate(s.mask) if ok), key=rank)
        return tuple(actions), None

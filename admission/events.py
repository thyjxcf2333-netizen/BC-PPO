"""Reuse the original priority queue but never round across a deadline."""
from dataclasses import dataclass
from fractions import Fraction

from environment.events import EventQueue
from .entities import exact


@dataclass(frozen=True, order=True)
class Event:
    time: Fraction
    kind: str
    key: str


def calendar(instance, horizon, release_delay=0):
    queue = EventQueue()
    queue.push(Event(horizon, "stop", ""))
    for i, sample in enumerate(instance.trace):
        if sample.time_s <= horizon:
            queue.push(Event(exact(sample.time_s), "capacity", str(i)))
    for r in instance.requests:
        queue.push(Event(exact(r.arrival_s), "arrival", r.request_id))
        queue.push(Event(exact(r.deadline_s), "deadline", r.request_id))
        if release_delay and exact(r.arrival_s)+release_delay < exact(r.deadline_s):
            queue.push(Event(exact(r.arrival_s)+release_delay, "release", r.request_id))
    while queue:
        batch = queue.pop_batch()
        time = batch[0].time
        # V1 groups up to 1e-9 s. Separate genuinely later events for strict deadlines.
        for event in batch:
            if event.time != time:
                queue.push(event)
        yield time, tuple(e for e in batch if e.time == time)

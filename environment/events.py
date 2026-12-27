from dataclasses import dataclass
from enum import StrEnum
from heapq import heappop, heappush

EPS = 1e-9


class Kind(StrEnum):
    ORDER_ARRIVAL = "ORDER_ARRIVAL"
    PRODUCTION_COMPLETE = "PRODUCTION_COMPLETE"
    COMPUTING_COMPLETE = "COMPUTING_COMPLETE"


@dataclass(frozen=True, order=True)
class Event:
    time: float
    kind: Kind
    key: str


class EventQueue:
    def __init__(self):
        self._heap = []

    def push(self, event):
        heappush(self._heap, event)

    def pop_batch(self):
        first = heappop(self._heap)
        batch = [first]
        while self._heap and self._heap[0].time <= first.time + EPS:
            batch.append(heappop(self._heap))
        return batch

    def __bool__(self):
        return bool(self._heap)

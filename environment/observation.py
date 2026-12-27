"""Policy-facing value types. Do not attach simulator objects here."""
from dataclasses import dataclass
from enum import StrEnum
from math import erfc, expm1, log, log1p, pi, sqrt


class State(StrEnum):
    PENDING = "Pending"
    READY = "Ready"
    RUNNING = "Running"
    COMPLETED = "Completed"


@dataclass(frozen=True)
class TaskView:
    id: str
    order: str
    arrival: float
    resource: str
    predecessors: tuple[str, ...]
    mean: float
    cv: float
    state: State
    ready: float | None
    start: float | None
    finish: float | None
    remaining: float


@dataclass(frozen=True)
class ResourceView:
    id: str
    kind: str
    capacity: int
    free: int
    running_remaining: tuple[float, ...]
    ready_count: int
    ready_work: float


@dataclass(frozen=True)
class Observation:
    time: float
    tasks: tuple[TaskView, ...]
    resources: tuple[ResourceView, ...]
    observed_intervals: tuple[float, ...]


@dataclass(frozen=True)
class Action:
    resource: str
    task: str


def _log_mills(x):
    # log(Q(x) / phi(x)), asymptotic expansion for the far right tail.
    u = 1 / x**2
    return -log(x) + log1p(u*(-1 + u*(3 + u*(-15 + u*(105 - 945*u)))))


def _log_sf(x):
    if x < 12:
        return log(erfc(x/sqrt(2))/2)
    return -.5*x*x - .5*log(2*pi) + _log_mills(x)


def remaining(mean, cv, elapsed):
    """Conditional residual life using the truncated first lognormal moment."""
    if elapsed <= 0:
        return mean
    if cv == 0:
        return max(mean - elapsed, 0.)
    v = log1p(cv**2)
    sigma = sqrt(v)
    z = (log(elapsed/mean) + v/2) / sigma
    if z - sigma >= 12:
        # Gaussian exponents cancel exactly in the conditional mean / age.
        ratio = _log_mills(z-sigma) - _log_mills(z)
    else:
        ratio = log(mean/elapsed) + _log_sf(z-sigma) - _log_sf(z)
    return max(0., elapsed * expm1(ratio))

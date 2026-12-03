
import heapq
import itertools
import math
import random
from collections import deque, namedtuple
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Callable, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sps


# static functions helpers
def _mean(x) -> float:
    return float(np.mean(x)) if len(x) else float("nan")


def _ratio(a, b) -> float:
    return a / b if b else float("nan")


def t_half_width(std, n, alpha=0.05) -> float:
    return sps.t.ppf(1 - alpha / 2, n - 1) * std / math.sqrt(n)


# =========================== adaptation of the distribution of the lab 5 =========================
@dataclass(frozen=True)
class Dist:
    kind: str = "exp"       # kind of the ditribution
    mean: float = 1.0       # mean in minutes
    cv2: float = 1.0        # squared coeff of variation (shapes all distributions)

    def sample(self, rng: random.Random) -> float:
        if self.kind == "exp":
            return rng.expovariate(1.0 / self.mean)

        elif self.kind == "lognormal":
            # derive lognormal shape from (mean, cv2)
            sigma2 = math.log(1.0 + self.cv2)
            sigma  = math.sqrt(sigma2)
            mu     = math.log(self.mean) - sigma2 / 2.0
            # using the rng for the whole simulation instead of the generator created in the lab5
            n = 12 # default size for distribution
            s = sum(rng.random() for _ in range(n))
            z = (s - n / 2.0) / math.sqrt(n / 12.0) 
            return math.exp(mu + sigma * z)

        elif self.kind == "erlang":
            # calculate cv2 as 1/k   k = round(1/cv2), scale = mean/k 
            k     = max(1, round(1.0 / self.cv2))
            scale = self.mean / k
            return sum(rng.expovariate(1.0 / scale) for _ in range(k))

        elif self.kind == "uniform":
            # Uniform[low, high] parameterised with mean and cv.
            # Clamped to cv2 <= 1/3 so that low >= 0 (required for positive service times).
            hw  = math.sqrt(3.0 * min(self.cv2, 1.0 / 3.0)) * self.mean
            low = max(0.0, self.mean - hw)
            return rng.uniform(low, 2.0 * self.mean - low)

        elif self.kind == "compound_poisson":
            # compound poisson readpted to the 
            a = 2.0 / self.cv2
            b = 2.0 / (self.cv2 * self.mean)
            n_items, q = 0, 1.0
            threshold  = math.exp(-a)
            while True:
                q *= rng.random()
                if q < threshold:
                    break
                n_items += 1
            # inverse cdf
            return sum(-math.log(max(1e-15, 1.0 - rng.random())) / b
                       for _ in range(n_items))

        else:
            raise ValueError(f"Unknown distribution kind: {self.kind!r}")


#==================== Parameters ===============================)
@dataclass
class Params:

    parking_capacity: int   = 4700      # parking or entrance
    max_outside_queue: int  = 200       # cars allowed to wait outside
    outside_patience: float = 15.0     # min before a waiting car reneges
    n_exit_gates: int       = 30        # automated payment booths
    gate_service: Dist      = field(default_factory=lambda: Dist("uniform", 0.75, 0.1))  # Uniform: payment at automated booth takes a bounded time

    # arrival
    arrival_rate: float    = 15.0       # cars / min at the reference level
    time_dependent: bool   = True
    # multipliers per clock-hour 0..23  (shape: low morning, peak noon/evening)
    hourly_profile: tuple  = field(default_factory=lambda: tuple([
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,   # 00-07
        0.3, 0.6, 0.9, 1.2,                          # 08-11
        1.5, 1.8, 1.6, 1.4,                          # 12-15
        1.3, 1.5, 1.7, 1.5,                          # 16-19
        1.2, 0.8, 0.3, 0.0,                          # 20-23
    ]))

    mean_group_size: float = 2.5 # from 1 to 4 people so i calculated the mean

    # routing probabilities (must sum to 1 for Markov)
    p_supermarket: float   = 0.35
    p_gallery: float       = 0.40
    p_foodcourt: float     = 0.25
    p_second_activity: float = 0.3

    # concourse
    # uniform distribution for walking a known corridor time is bounded between a min and max distance
    concourse_walk: Dist   = field(default_factory=lambda: Dist("uniform", 3.0, 0.1))

    # supermarket 
    supermarket_capacity: int = 3000 
    shopping_time: Dist    = field(default_factory=lambda: Dist("lognormal", 35.0, 0.5))
    n_cashiers: int        = 30
    # compound poisson for cashier scans poisson(4) items, each takes exp time
    # mean=3 min, cv2=0.5 so a=4 items 
    checkout_service: Dist = field(default_factory=lambda: Dist("compound_poisson", 3.0, 0.5))

    # gallery / entertainment
    n_shops: int           = 100
    shop_capacity: int     = 50
    mean_shops_visited: float = 4.0
    # compound posisson  visitor examines poisson(4) items per shop, each takes Exp time
    # mean=8 min, cv2=0.5 so a=4 items
    shop_dwell: Dist       = field(default_factory=lambda: Dist("compound_poisson", 8.0, 0.5))

    # food court (
    n_counters: int        = 20
    order_service: Dist    = field(default_factory=lambda: Dist("exp", 2.0))
    n_tables: int          = 500
    meal_time: Dist        = field(default_factory=lambda: Dist("lognormal", 30.0, 0.4))
    fc_queue_patience: float = 10.0     # min customer reneges if no counter free
    blocking: bool         = True       # False = infinite tables

    # simulation
    sim_time: float        = 14 * 60.0  # min  from 8 to 22 
    t_start_hour: float    = 8.0
    warmup: float          = 0.0
    sample_period: float   = 1.0        # min 
    seed: int              = 42         # answer to universe


# ===================================entities================================
class Zone(Enum):
    outside            = 0
    parking_walk       = 1
    concourse          = 2
    supermarket        = 3
    supermarket_checkout = 4
    gallery            = 5
    fc_queue           = 6
    fc_ordering        = 7
    fc_blocked         = 8
    fc_eating          = 9
    exit_queue         = 10
    exit_payment       = 11
    gone               = 12


class Activity(Enum):
    supermarket = 0
    gallery     = 1
    foodcourt   = 2


@dataclass
class Visitor:
    id: int
    t_arrival: float
    n_people: int    = 1
    plan: list       = field(default_factory=list)
    zone: Zone       = Zone.outside
    t_parked: Optional[float]  = None
    t_exit: Optional[float]    = None
    shops_left: int  = 0
    done: bool       = False
    outcome: Optional[str] = None
    time_in: dict    = field(default_factory=dict)
    _zone_enter: float = 0.0


@dataclass
class Station:
    # FCFS server pool
    name: str
    servers: int
    busy: int    = 0
    blocked: int = 0        # servers held by finished-but-stuck customers
    queue: deque = field(default_factory=deque)

    def free(self) -> int:
        return self.servers - self.busy - self.blocked


@dataclass
class Place:
    name: str
    capacity: int
    occupied: int = 0
    queue: deque  = field(default_factory=deque)

    def has_room(self, n: int = 1) -> bool:
        return self.occupied + n <= self.capacity


class EventType(Enum):
    car_arrival      = 0
    outside_renege   = 1
    parked           = 2
    concourse_done   = 3
    supermarket_done = 4
    checkout_done    = 5
    shop_visit_done  = 6
    fc_queue_renege  = 7
    order_done       = 8
    meal_done        = 9
    gate_done        = 10
    sample           = 11


@dataclass(order=True)
class Event:
    time: float
    seq: int
    type: EventType = field(compare=False)
    data: dict      = field(compare=False, default_factory=dict)


# ========================= Statistics =================================
VisitRecord = namedtuple(
    "VisitRecord",
    "t_arrival n_people outcome sojourn wait_parking wait_fc first_activity"
)

class Stats:
    def __init__(self, p: Params):
        self.p                = p
        self.visits: list[VisitRecord] = []
        self.n_arrivals_total  = 0
        self.n_balked          = 0
        self.n_reneged_outside = 0
        self.n_reneged_fc      = 0
        self.n_fc_visitors     = 0   # visitors who attempted to use food court
        self.n_censored        = 0   # visitors still inside at sim end = ghost
        self.last_t           = 0.0
        self.area: dict       = {}       # time-integral of each occupancy
        self.ts_t: list       = []       # sample times
        self.ts_occ: dict     = {}       # sampled occupancy time-series

    def update_time(self, t: float, occ: dict) -> None:
        dt = t - self.last_t
        if dt <= 0:
            return
        for k, v in occ.items():
            self.area[k] = self.area.get(k, 0.0) + v * dt
        self.last_t = t

    def record_visit(self, v: Visitor) -> None:
        if v.t_arrival < self.p.warmup:
            return
        sojourn  = (v.t_exit - v.t_arrival) if v.t_exit is not None else float("nan")
        wait_parking = v.time_in.get(Zone.outside, 0.0)
        wait_fc      = v.time_in.get(Zone.fc_queue, 0.0)
        first        = v.plan[0] if v.plan else None
        self.visits.append(VisitRecord(
            t_arrival=v.t_arrival,
            n_people=v.n_people,
            outcome=v.outcome,
            sojourn=sojourn,
            wait_parking=wait_parking,
            wait_fc=wait_fc,
            first_activity=first,
        ))

    def summary(self) -> dict:
        T = self.p.sim_time
        served  = [r for r in self.visits if r.outcome == "served"]
        all_v   = self.visits
        n_total = len(all_v)
        # visitors who actually waited for parking (parking was full when they arrived)
        waited_park = [r for r in all_v if r.wait_parking > 0]
        waited_fc   = [r for r in all_v if r.wait_fc   > 0]
        # peak queue lengths from sampled time series
        def _peak(key: str) -> float:
            occ = self.ts_occ.get(key, [])
            return float(max(occ)) if occ else 0.0
        park_occ  = np.array(self.ts_occ.get("parking", [0]))
        full_idx  = np.where(park_occ >= self.p.parking_capacity)[0]
        return {
            "n_arrivals":           self.n_arrivals_total,
            "n_completed":          n_total,
            "n_served":             len(served),
            "n_censored":           self.n_censored,
            "n_balked":             self.n_balked,
            "n_reneged_outside":    self.n_reneged_outside,
            "n_reneged_fc":         self.n_reneged_fc,
            "n_fc_visitors":        self.n_fc_visitors,
            "mean sojourn":         _mean([r.sojourn for r in served]),
            # conditional waits: mean only over visitors who actually waited
            "cond mean wait parking": _mean([r.wait_parking for r in waited_park]),
            "cond mean wait fc":      _mean([r.wait_fc      for r in waited_fc]),
            "P(car waits)":         _ratio(len(waited_park), self.n_arrivals_total),
            "p balk":               _ratio(self.n_balked,          self.n_arrivals_total),
            "p renege outside":     _ratio(self.n_reneged_outside,  self.n_arrivals_total),
            # divided by all arrivals (comparable across experiments)
            "p renege fc":          _ratio(self.n_reneged_fc, self.n_arrivals_total),
            # divided by food-court visitors
            "p renege fc per fc":   _ratio(self.n_reneged_fc, self.n_fc_visitors),
            "parking utilization":  _ratio(self.area.get("parking", 0.0),
                                           T * self.p.parking_capacity),
            "supermarket utilization": _ratio(self.area.get("supermarket", 0.0),
                                              T * self.p.supermarket_capacity),
            "cashier utilization":  _ratio(self.area.get("cashiers_busy", 0.0),
                                           T * self.p.n_cashiers),
            "counter utilization":  _ratio(self.area.get("counters_busy", 0.0),
                                           T * self.p.n_counters),
            "counter blocked frac": _ratio(self.area.get("counters_blocked", 0.0),
                                           T * self.p.n_counters),
            "table utilization":    _ratio(self.area.get("tables", 0.0),
                                           T * self.p.n_tables),
            "gate utilization":     _ratio(self.area.get("gates_busy", 0.0),
                                           T * self.p.n_exit_gates),
            "mean outside queue":   _ratio(self.area.get("outside_queue", 0.0), T),
            "mean fc queue":        _ratio(self.area.get("fc_queue", 0.0),      T),
            "mean exit queue":      _ratio(self.area.get("exit_queue", 0.0),    T),
            # peak values from sampled time series
            "peak cashier queue":   _peak("cashier_queue"),
            "peak sm entry queue":  _peak("sm_entry_queue"),
            "peak outside queue":   _peak("outside_queue"),
            "minutes parking full": len(full_idx) * self.p.sample_period,
        }


# ================================Simulation===========================================
class MallSim:
    def __init__(self, p: Params):
        self.p        = p
        self.rng      = random.Random(p.seed)
        self.t        = 0.0
        self.FES      = []
        self._seq     = itertools.count()
        self._vid     = itertools.count()
        self.stats    = Stats(p)
        self.outside_queue:    deque = deque()
        self.fc_blocked_queue: deque = deque()
        self.fc_queue:         deque = deque()
        self._visitors: dict         = {}
        self._init_mall()

    # ---- setup ----
    def _init_mall(self):
        p = self.p
        self.parking     = Place("parking",     p.parking_capacity)
        self.supermarket = Place("supermarket", p.supermarket_capacity)
        self.cashiers    = Station("cashiers",  p.n_cashiers)
        self.shops       = [Place(f"shop_{i}", p.shop_capacity) for i in range(p.n_shops)]
        self.counters    = Station("counters",  p.n_counters)
        self.tables      = Place("tables",      p.n_tables)
        self.gates       = Station("gates",     p.n_exit_gates)

    # ------- helpers ------
    def schedule(self, delay: float, etype: EventType, **data):
        heapq.heappush(self.FES, Event(self.t + delay, next(self._seq), etype, data))

    def clock_hour(self, t: Optional[float] = None) -> float:
        t = self.t if t is None else t
        return (self.p.t_start_hour + t / 60.0) % 24

    def current_arrival_rate(self, t: float) -> float:
        if not self.p.time_dependent:
            return self.p.arrival_rate
        h = int(self.clock_hour(t)) % 24
        return self.p.arrival_rate * self.p.hourly_profile[h]

    def next_arrival_delay(self) -> float:
        # Lewis Shedler:  accumulate rejected candidate times
        lam_max = self.p.arrival_rate * max(self.p.hourly_profile)
        if lam_max == 0:
            return self.p.sim_time
        accumulated = 0.0
        while True:
            candidate    = self.rng.expovariate(lam_max)
            accumulated += candidate
            lam_t        = self.current_arrival_rate(self.t + accumulated)
            if self.rng.random() < lam_t / lam_max:
                return accumulated

    def sample_group_size(self) -> int:
        p = 1.0 / self.p.mean_group_size
        return max(1, int(math.ceil(math.log(self.rng.random()) / math.log(1 - p))))

    def make_plan(self, v: Visitor) -> list:
        r = self.rng.random()
        if r < self.p.p_supermarket:
            first = Activity.supermarket
        elif r < self.p.p_supermarket + self.p.p_gallery:
            first = Activity.gallery
        else:
            first = Activity.foodcourt
        plan = [first]
        if self.rng.random() < self.p.p_second_activity:
            others = [a for a in Activity if a != first]
            plan.append(self.rng.choice(others))
        return plan

    def occupancies(self) -> dict:
        return {
            "parking":           self.parking.occupied,
            "supermarket":       self.supermarket.occupied,
            "cashiers_busy":     self.cashiers.busy,
            "cashier_queue":     len(self.cashiers.queue),
            "sm_entry_queue":    len(self.supermarket.queue),
            "counters_busy":     self.counters.busy,
            "counters_blocked":  self.counters.blocked,
            "tables":            self.tables.occupied,
            "gates_busy":        self.gates.busy,
            "outside_queue":     len(self.outside_queue),
            "fc_queue":          len(self.fc_queue),
            "exit_queue":        len(self.gates.queue),
        }

    def _enter_zone(self, v: Visitor, zone: Zone):
        v.zone       = zone
        v._zone_enter = self.t

    def _leave_zone(self, v: Visitor):
        elapsed          = self.t - v._zone_enter
        v.time_in[v.zone] = v.time_in.get(v.zone, 0.0) + elapsed

    def next_stage(self, v: Visitor):
       # route visitor after concourse
        if not v.plan:
            self.start_exit(v)
            return
        activity = v.plan.pop(0)
        if activity == Activity.supermarket:
            self.enter_supermarket(v)
        elif activity == Activity.gallery:
            self.enter_gallery(v)
        else:
            self.enter_foodcourt(v)

    # arrival and parking handlers 
    def on_car_arrival(self, ev: Event):
        self.schedule(self.next_arrival_delay(), EventType.car_arrival)
        vid = next(self._vid)
        v   = Visitor(id=vid, t_arrival=self.t, n_people=self.sample_group_size())
        v.plan = self.make_plan(v)
        self._visitors[vid] = v
        self.stats.update_time(self.t, self.occupancies())
        self.stats.n_arrivals_total += 1

        if self.parking.has_room():
            self.parking.occupied += 1
            v.t_parked = self.t
            self._enter_zone(v, Zone.parking_walk)
            self.schedule(self.p.concourse_walk.sample(self.rng), EventType.parked, vid=vid)
        elif len(self.outside_queue) < self.p.max_outside_queue:
            self._enter_zone(v, Zone.outside)
            self.outside_queue.append(v)
            self.schedule(self.p.outside_patience, EventType.outside_renege, vid=vid)
        else:
            v.done      = True
            v.outcome   = "balked"
            v.t_exit    = self.t
            self.stats.n_balked += 1
            self.stats.record_visit(v)

    def on_outside_renege(self, ev: Event):
        v = self._visitors[ev.data["vid"]]
        if v.done or v.zone != Zone.outside:
            return
        self._leave_zone(v)
        v.done   = True
        v.outcome = "reneged_outside"
        v.t_exit = self.t
        self.stats.n_reneged_outside += 1
        try:
            self.outside_queue.remove(v)
        except ValueError:
            pass
        self.stats.record_visit(v)

    def on_parked(self, ev: Event):
        v = self._visitors[ev.data["vid"]]
        if v.done:
            return
        self._leave_zone(v)
        self._enter_zone(v, Zone.concourse)
        self.schedule(self.p.concourse_walk.sample(self.rng), EventType.concourse_done, vid=v.id)

    def on_concourse_done(self, ev: Event):
        v = self._visitors[ev.data["vid"]]
        if v.done:
            return
        self._leave_zone(v)
        self.next_stage(v)

    # ---- supermarket ----
    def enter_supermarket(self, v: Visitor):
        self._enter_zone(v, Zone.supermarket)
        if self.supermarket.has_room(v.n_people):
            self.supermarket.occupied += v.n_people
            self.schedule(self.p.shopping_time.sample(self.rng), EventType.supermarket_done, vid=v.id)
        else:
            self.supermarket.queue.append(v)

    def on_supermarket_done(self, ev: Event):
        v = self._visitors[ev.data["vid"]]
        if v.done:
            return
        if self.cashiers.free() > 0:
            self.cashiers.busy += 1
            self._enter_zone(v, Zone.supermarket_checkout)
            self.schedule(self.p.checkout_service.sample(self.rng), EventType.checkout_done, vid=v.id)
        else:
            self.cashiers.queue.append(v)

    def on_checkout_done(self, ev: Event):
        v = self._visitors[ev.data["vid"]]
        if v.done:
            return
        self._leave_zone(v)
        self.cashiers.busy     -= 1
        self.supermarket.occupied -= v.n_people
        while (self.supermarket.queue
               and self.supermarket.has_room(self.supermarket.queue[0].n_people)):
            nxt = self.supermarket.queue.popleft()
            self.supermarket.occupied += nxt.n_people
            self.schedule(self.p.shopping_time.sample(self.rng), EventType.supermarket_done, vid=nxt.id)
        if self.cashiers.queue:
            nxt = self.cashiers.queue.popleft()
            self.cashiers.busy += 1
            self._enter_zone(nxt, Zone.supermarket_checkout)
            self.schedule(self.p.checkout_service.sample(self.rng), EventType.checkout_done, vid=nxt.id)
        self._enter_zone(v, Zone.concourse)
        self.schedule(self.p.concourse_walk.sample(self.rng), EventType.concourse_done, vid=v.id)

    # ---- gallery --
    def enter_gallery(self, v: Visitor):
        v.shops_left = max(1, round(self.rng.gauss(
            self.p.mean_shops_visited, self.p.mean_shops_visited * 0.3
        )))
        self._visit_next_shop(v)

    def _visit_next_shop(self, v: Visitor):
        candidates = [s for s in self.shops if s.has_room()]
        if not candidates:
            self.schedule(1.0, EventType.shop_visit_done, vid=v.id, retry=True)
            return
        shop = self.rng.choice(candidates)
        shop.occupied    += 1
        v._current_shop   = shop.name
        self._enter_zone(v, Zone.gallery)
        self.schedule(self.p.shop_dwell.sample(self.rng), EventType.shop_visit_done, vid=v.id, retry=False)

    def on_shop_visit_done(self, ev: Event):
        v = self._visitors[ev.data["vid"]]
        if v.done:
            return
        if ev.data.get("retry"):
            self._visit_next_shop(v)
            return
        shop_name = getattr(v, "_current_shop", None)
        if shop_name:
            for s in self.shops:
                if s.name == shop_name:
                    s.occupied -= 1
                    break
        v.shops_left -= 1
        if v.shops_left > 0:
            self._visit_next_shop(v)
        else:
            self._leave_zone(v)
            self._enter_zone(v, Zone.concourse)
            self.schedule(self.p.concourse_walk.sample(self.rng), EventType.concourse_done, vid=v.id)

    # --- food court ---
    def enter_foodcourt(self, v: Visitor):
        self.stats.n_fc_visitors += 1
        if self.counters.free() > 0:
            self.counters.busy += 1
            self._enter_zone(v, Zone.fc_ordering)
            self.schedule(self.p.order_service.sample(self.rng), EventType.order_done, vid=v.id)
        else:
            self._enter_zone(v, Zone.fc_queue)
            self.fc_queue.append((v, self.t))
            self.schedule(self.p.fc_queue_patience, EventType.fc_queue_renege, vid=v.id)

    def on_fc_queue_renege(self, ev: Event):
        v = self._visitors[ev.data["vid"]]
        if v.done or v.zone != Zone.fc_queue:
            return
        self._leave_zone(v)
        self.fc_queue = deque((x, t) for x, t in self.fc_queue if x.id != v.id)
        v.done    = True
        v.outcome = "reneged_fc"
        v.t_exit  = self.t
        self.stats.n_reneged_fc += 1
        self.stats.record_visit(v)
        self._release_parking()

    def on_order_done(self, ev: Event):
        v = self._visitors[ev.data["vid"]]
        if v.done:
            return
        self._leave_zone(v)
        if self.tables.has_room():
            self.tables.occupied  += 1
            self.counters.busy    -= 1
            self._enter_zone(v, Zone.fc_eating)
            self.schedule(self.p.meal_time.sample(self.rng), EventType.meal_done, vid=v.id)
            self._serve_fc_queue()
        elif self.p.blocking:
            self.counters.busy    -= 1
            self.counters.blocked += 1
            self._enter_zone(v, Zone.fc_blocked)
            self.fc_blocked_queue.append(v)
        else:
            self.counters.busy -= 1
            self._enter_zone(v, Zone.fc_eating)
            self.schedule(self.p.meal_time.sample(self.rng), EventType.meal_done, vid=v.id)
            self._serve_fc_queue()

    def on_meal_done(self, ev: Event):
        v = self._visitors[ev.data["vid"]]
        if v.done:
            return
        self._leave_zone(v)
        self.tables.occupied -= 1
        if self.fc_blocked_queue:
            blocked = self.fc_blocked_queue.popleft()
            self.counters.blocked -= 1
            self.tables.occupied  += 1
            self._leave_zone(blocked)
            self._enter_zone(blocked, Zone.fc_eating)
            self.schedule(self.p.meal_time.sample(self.rng), EventType.meal_done, vid=blocked.id)
            self._serve_fc_queue()
        self._enter_zone(v, Zone.concourse)
        self.schedule(self.p.concourse_walk.sample(self.rng), EventType.concourse_done, vid=v.id)

    def _serve_fc_queue(self):
        while self.fc_queue and self.counters.free() > 0:
            nxt, _t = self.fc_queue.popleft()
            if nxt.done:
                continue
            self.counters.busy += 1
            self._leave_zone(nxt)
            self._enter_zone(nxt, Zone.fc_ordering)
            self.schedule(self.p.order_service.sample(self.rng), EventType.order_done, vid=nxt.id)
            break

    # --- exit ---
    def start_exit(self, v: Visitor):
        if self.gates.free() > 0:
            self.gates.busy += 1
            self._enter_zone(v, Zone.exit_payment)
            self.schedule(self.p.gate_service.sample(self.rng), EventType.gate_done, vid=v.id)
        else:
            self._enter_zone(v, Zone.exit_queue)
            self.gates.queue.append(v)

    def _release_parking(self):
        self.parking.occupied -= 1
        while self.outside_queue:
            nxt = self.outside_queue.popleft()
            if nxt.done:
                continue
            self._leave_zone(nxt)
            self.parking.occupied += 1
            nxt.t_parked = self.t
            self._enter_zone(nxt, Zone.parking_walk)
            self.schedule(self.p.concourse_walk.sample(self.rng), EventType.parked, vid=nxt.id)
            break

    def on_gate_done(self, ev: Event):
        v = self._visitors[ev.data["vid"]]
        if v.done:
            return
        self._leave_zone(v)
        self.gates.busy -= 1
        v.done    = True
        v.outcome = "served"
        v.t_exit  = self.t
        self.stats.record_visit(v)
        self._release_parking()
        if self.gates.queue:
            nxt = self.gates.queue.popleft()
            self.gates.busy += 1
            self._leave_zone(nxt)
            self._enter_zone(nxt, Zone.exit_payment)
            self.schedule(self.p.gate_service.sample(self.rng), EventType.gate_done, vid=nxt.id)

    # --- sampling ---
    def on_sample(self, ev: Event):
        occ = self.occupancies()
        self.stats.ts_t.append(self.t)
        for k, v in occ.items():
            self.stats.ts_occ.setdefault(k, []).append(v)
        if self.t + self.p.sample_period <= self.p.sim_time:
            self.schedule(self.p.sample_period, EventType.sample)

    # --- main loop ---
    def run(self) -> dict:
        self.schedule(0.0, EventType.car_arrival)
        self.schedule(0.0, EventType.sample)
        handlers: dict[EventType, Callable] = {
            EventType.car_arrival:      self.on_car_arrival,
            EventType.outside_renege:   self.on_outside_renege,
            EventType.parked:           self.on_parked,
            EventType.concourse_done:   self.on_concourse_done,
            EventType.supermarket_done: self.on_supermarket_done,
            EventType.checkout_done:    self.on_checkout_done,
            EventType.shop_visit_done:  self.on_shop_visit_done,
            EventType.fc_queue_renege:  self.on_fc_queue_renege,
            EventType.order_done:       self.on_order_done,
            EventType.meal_done:        self.on_meal_done,
            EventType.gate_done:        self.on_gate_done,
            EventType.sample:           self.on_sample,
        }
        while self.FES:
            ev = heapq.heappop(self.FES)
            if ev.time > self.p.sim_time:
                break
            self.stats.update_time(ev.time, self.occupancies())
            self.t = ev.time
            handlers[ev.type](ev)
        self.t = self.p.sim_time
        self.stats.update_time(self.p.sim_time, self.occupancies())
        # record every visitor still inside as censored so sojourn doen't have bias 
        for v in self._visitors.values():
            if not v.done:
                v.done    = True
                v.outcome = "censored"
                v.t_exit  = self.p.sim_time
                self.stats.n_censored += 1
                self.stats.record_visit(v)
        return self.stats.summary()



# ====================== Output analysis ======================
# Non-stationary arrivals -> terminating simulation of one day -> independent replications (batch means or MSER only make sense for the stationary Markov-check configuration
def run_replications(p: Params, n_reps: int = 30) -> pd.DataFrame:
# one replication
    rows = []
    for i in range(n_reps):
        sim = MallSim(replace(p, seed=p.seed + i))
        rows.append(sim.run())
    return pd.DataFrame(rows)

# Mean +- 95% t CI for every KPI over n_reps independent replications
def replications_ci(p: Params, n_reps: int = 30) -> pd.DataFrame:
    df = run_replications(p, n_reps)
    result = {}
    for col in df.columns:
        vals = df[col].dropna().values
        m    = float(np.mean(vals))
        s    = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        hw   = t_half_width(s, len(vals)) if len(vals) > 1 else 0.0
        result[col] = {"mean": m, "half_width": hw,
                       "ci_low": m - hw, "ci_high": m + hw}
    return pd.DataFrame(result).T


#Vary one parameter return mean +- half-width for every requested kpi
def sweep_param(base: Params, field_name: str, values,
                kpis: list, n_reps: int = 20) -> pd.DataFrame:
    rows = []
    for v in values:
        p   = replace(base, **{field_name: v})
        df  = run_replications(p, n_reps)
        row = {field_name: v}
        for k in kpis:
            vals        = df[k].dropna().values
            m           = float(np.mean(vals))
            s           = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            row[k]      = m
            row[k + " hw"] = t_half_width(s, len(vals)) if len(vals) > 1 else 0.0
        rows.append(row)
        print(f"  {field_name}={v}  done")
    return pd.DataFrame(rows)


# occupacu of each area vs time of day over the replication average, also stored the per-key
def mean_time_series(p: Params, n_reps: int = 20) -> pd.DataFrame:
    all_ts: dict = {}
    ref_t        = None
    for i in range(n_reps):
        sim = MallSim(replace(p, seed=p.seed + i))
        sim.run()
        ref_t = sim.stats.ts_t
        for k, vals in sim.stats.ts_occ.items():
            all_ts.setdefault(k, []).append(vals)
    min_len = min(len(v[0]) for v in all_ts.values())
    df = pd.DataFrame({"t_min": ref_t[:min_len]})
    df["clock_hour"] = p.t_start_hour + df["t_min"] / 60.0
    for k, reps in all_ts.items():
        mat         = np.array([r[:min_len] for r in reps])
        df[k]       = mat.mean(axis=0)
        df[k + "_std"] = mat.std(axis=0, ddof=1) if len(reps) > 1 else np.zeros(min_len)
    return df


# ================================  MARKOV CTMC =================================
# idealized version use the Poisson as arrivals and exponential for everything.
def markov_params(base: Params) -> Params:
# Memory less routing 
    exp_mean = lambda d: Dist("exp", d.mean)
    return replace(
        base,
        time_dependent    = False,
        blocking          = False,
        p_second_activity = 0.0,
        concourse_walk    = Dist("exp", 0.01),
        shopping_time     = exp_mean(base.shopping_time),
        shop_dwell        = exp_mean(base.shop_dwell),
        checkout_service  = exp_mean(base.checkout_service),
        order_service     = exp_mean(base.order_service),
        meal_time         = exp_mean(base.meal_time),
        gate_service      = exp_mean(base.gate_service),
    )

# Erlang bb loss probability for M/M/c
def erlang_b(c: int, a: float) -> float:
    inv = 1.0
    for k in range(1, c + 1):
        inv = 1.0 + inv * k / a
    return 1.0 / inv

# erlang c for the probability of wait in M/M/c
def erlang_c(c: int, a: float) -> float:
    if a >= c:
        return 1.0
    rho = a / c
    b   = erlang_b(c, a)
    return b / (1.0 - rho * (1.0 - b))

# continous time of markov idealization 
def ctmc_reference(p: Params) -> dict:
    lam = p.arrival_rate                        # cars/min in stationarity 

    # cashiers M/M/c : one job per car group
    lam_sm = lam * p.p_supermarket
    mu_co  = 1.0 / p.checkout_service.mean
    a_co   = lam_sm / mu_co
    ec_cashiers       = erlang_c(p.n_cashiers, a_co) if a_co < p.n_cashiers else 1.0
    mean_wait_cashier = (ec_cashiers / (p.n_cashiers * mu_co - lam_sm)
                         if a_co < p.n_cashiers else float("inf"))

    # Food counters M/M/c : one job per car group
    lam_fc = lam * p.p_foodcourt
    mu_ord = 1.0 / p.order_service.mean
    a_fc   = lam_fc / mu_ord
    ec_fc       = erlang_c(p.n_counters, a_fc) if a_fc < p.n_counters else 1.0
    mean_wait_fc = (ec_fc / (p.n_counters * mu_ord - lam_fc)
                    if a_fc < p.n_counters else float("inf"))

    # parking erlang b  (rough: mean stay almost 90 min)
    mu_park          = 1.0 / 90.0
    p_loss_parking   = erlang_b(p.parking_capacity, lam / mu_park)

    return {
        "ctmc p loss parking":        p_loss_parking,
        "ctmc cashier utilization":   _ratio(a_co, p.n_cashiers),
        "ctmc mean wait cashier":     mean_wait_cashier,
        "ctmc counter utilization":   _ratio(a_fc, p.n_counters),
        "ctmc mean wait fc":          mean_wait_fc,
        "Erlang C cashiers":          ec_cashiers,
        "Erlang C counters":          ec_fc,
    }


# ======================= Plots ============================================

def errorbar_plot(df: pd.DataFrame, x: str, series: list,
                  ylabel: str, fname: str, ref: Optional[str] = None):
    plt.figure(figsize=(6, 4))
    for s in series:
        hw_col = s + " hw"
        yerr   = df[hw_col].values if hw_col in df.columns else None
        plt.errorbar(df[x], df[s], yerr=yerr, marker="o", capsize=3, label=s)
    if ref is not None and ref in df.columns:
        plt.plot(df[x], df[ref], "r-s", label=ref)
    plt.xlabel(x)
    plt.ylabel(ylabel)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fname, dpi=200)
    plt.close()
    print(f"Saved {fname}")


def plot_n_tables_sweep(df: pd.DataFrame, fname: str = "mall_sweep_n_tables.png"):
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax2 = ax1.twinx()

    color_soj = "steelblue"
    color_blk = "darkorange"
    color_util = "seagreen"

    x = df["n_tables"]
    for col, hw_col, ax, color, marker, label in [
        ("mean sojourn",        "mean sojourn hw",        ax1, color_soj,  "o", "mean sojourn (min)"),
        ("counter blocked frac","counter blocked frac hw", ax2, color_blk,  "s", "counter blocked frac"),
        ("counter utilization", "counter utilization hw",  ax2, color_util, "^", "counter utilization"),
    ]:
        yerr = df[hw_col].values if hw_col in df.columns else None
        ax.errorbar(x, df[col], yerr=yerr, marker=marker, capsize=4,
                    color=color, label=label)

    ax1.set_xlabel("n_tables (food court seats)")
    ax1.set_ylabel("mean sojourn (min)", color=color_soj)
    ax1.tick_params(axis="y", labelcolor=color_soj)
    ax2.set_ylabel("fraction (0–1)", color="dimgray")
    ax2.set_ylim(0, 1)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper right")
    ax1.set_title("Effect of table count on sojourn and counter back-pressure")
    ax1.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fname, dpi=200)
    plt.close()
    print(f"Saved {fname}")


def plot_blocking_comparison(df_block: pd.DataFrame,
                              fname: str = "mall_blocking_comparison.png"):
    panels = [
        ("mean sojourn",         "Mean sojourn (min)",          "min"),
        ("counter blocked frac", "Counter blocked fraction",    "fraction"),
        ("counter utilization",  "Counter utilization",         "fraction"),
        ("table utilization",    "Table utilization",           "fraction"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    colors = ["steelblue", "darkorange"]
    for ax, (kpi, title, unit) in zip(axes.flat, panels):
        x     = np.arange(len(df_block))
        width = 0.5
        for i, (_, row) in enumerate(df_block.iterrows()):
            hw_col = kpi + " hw"
            ax.bar(x[i], row[kpi], width, yerr=row.get(hw_col, 0),
                   capsize=5, color=colors[i], alpha=0.85,
                   label=f"blocking={row['blocking']}")
        ax.set_xticks(x)
        ax.set_xticklabels([f"blocking={r['blocking']}" for _, r in df_block.iterrows()])
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.grid(alpha=0.3, axis="y")
        if kpi in ("counter blocked frac", "counter utilization", "table utilization"):
            ax.set_ylim(0, 1)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.85)
               for c in colors[:len(df_block)]]
    labels  = [f"blocking={r['blocking']}" for _, r in df_block.iterrows()]
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=9,
               bbox_to_anchor=(0.5, 1.02))
    plt.suptitle("Effect of table blocking ON vs OFF", y=1.04, fontsize=11)
    plt.tight_layout()
    plt.savefig(fname, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {fname}")


def plot_arrival_sweep(base: Params, fname: str = "mall_arrival_sweep.png"):

    # fine grid around the threshold, plus coarse tail
    rates = list(range(15, 31)) + [33, 36, 40, 45, 50]
    kpis  = ["mean sojourn", "parking utilization", "cashier utilization",
             "counter utilization", "p balk", "p renege outside",
             "p renege fc per fc", "P(car waits)", "peak cashier queue",
             "peak outside queue"]
    rows  = []
    for lam in rates:
        p_lam = replace(base, arrival_rate=lam)
        df_rep = run_replications(p_lam, n_reps=10)
        row = {"arrival_rate": lam}
        for k in kpis:
            vals       = df_rep[k].dropna().values
            m          = float(np.mean(vals))
            hw         = t_half_width(float(np.std(vals, ddof=1)), len(vals)) if len(vals) > 1 else 0.0
            row[k]     = m
            row[k+" hw"] = hw
        rows.append(row)
        print(f"  arrival_rate={lam}  P(car waits)={row['P(car waits)']:.3f}  done")
    df = pd.DataFrame(rows)

    lam_default = base.arrival_rate
    # first lambda where P(car waits) > 1 
    threshold_rows = df[df["P(car waits)"] > 0.01]
    lam_star = threshold_rows["arrival_rate"].iloc[0] if len(threshold_rows) else None

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    def _eb(ax, col, label, marker):
        hw_col = col + " hw"
        yerr   = df[hw_col].values if hw_col in df.columns else None
        ax.errorbar(df["arrival_rate"], df[col], yerr=yerr,
                    marker=marker, capsize=3, label=label)

    # axes 0: mean sojourn
    ax = axes[0, 0]
    _eb(ax, "mean sojourn", "mean sojourn", "o")
    ax.axvline(lam_default, color="gray", ls=":", lw=1.3, label=f"default λ={lam_default}")
    if lam_star:
        ax.axvline(lam_star, color="red", ls="--", lw=1.3, label=f"P(wait)>1% at λ={lam_star}")
    ax.set_xlabel("arrival rate λ (cars/min)"); ax.set_ylabel("min")
    ax.set_title("Mean sojourn time vs λ"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # axes 1: utilizations
    ax = axes[0, 1]
    for col, marker, label in [("parking utilization",  "o", "parking"),
                                 ("cashier utilization",  "s", "cashiers"),
                                 ("counter utilization",  "^", "counters")]:
        _eb(ax, col, label, marker)
    ax.axvline(lam_default, color="gray", ls=":", lw=1.3)
    if lam_star:
        ax.axvline(lam_star, color="red", ls="--", lw=1.3)
    ax.axhline(1.0, color="k", ls=":", lw=0.8)
    ax.set_ylim(0, 1.1); ax.set_xlabel("arrival rate λ (cars/min)")
    ax.set_ylabel("utilization"); ax.set_title("Utilizations vs λ")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # axes 2: loss probabilities
    ax = axes[1, 0]
    for col, marker, label in [("p balk",           "o", "p balk"),
                                 ("p renege outside", "s", "p renege (parking)"),
                                 ("p renege fc per fc","^", "p renege fc (per fc visitor)")]:
        _eb(ax, col, label, marker)
    if lam_star:
        ax.axvline(lam_star, color="red", ls="--", lw=1.3, label=f"λ* = {lam_star}")
    ax.set_xlabel("arrival rate λ (cars/min)"); ax.set_ylabel("probability")
    ax.set_title("Loss probabilities vs λ"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # axis 3: critical regime p(car waits) and peak cashier queue
    ax  = axes[1, 1]
    ax2 = ax.twinx()
    _eb(ax,  "P(car waits)",      "P(car waits)",      "o")
    _eb(ax2, "peak cashier queue","peak cashier queue", "s")
    if lam_star:
        ax.axvline(lam_star, color="red", ls="--", lw=1.3, label=f"λ* = {lam_star}")
    ax.set_xlabel("arrival rate λ (cars/min)")
    ax.set_ylabel("P(car waits)", color="steelblue")
    ax2.set_ylabel("peak cashier queue", color="darkorange")
    ax.tick_params(axis="y", labelcolor="steelblue")
    ax2.tick_params(axis="y", labelcolor="darkorange")
    ax.set_title("Critical regime indicators"); ax.grid(alpha=0.3)
    lines1, lab1 = ax.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lab1 + lab2, fontsize=8)

    plt.tight_layout()
    plt.savefig(fname, dpi=200)
    plt.close()
    print(f"Saved {fname}")
    return df


# Occpupacy time series accroas the replication
def plot_time_series(ts: pd.DataFrame, p: Params,
                     fname: str = "mall_time_series.png"):
 
    panels = [
        ("parking",        p.parking_capacity,     "Parking occupancy"),
        ("supermarket",    p.supermarket_capacity,  "Supermarket occupancy"),
        ("cashier_queue",  p.n_cashiers * 20,       "Cashier queue (hidden bottleneck)"),
        ("tables",         p.n_tables,              "Food court tables"),
        ("counters_busy",  p.n_counters,            "Food counters (busy)"),
        ("fc_queue",       p.n_counters * 5,        "FC waiting queue"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for ax, (key, cap, title) in zip(axes.flat, panels):
        if key not in ts.columns:
            ax.set_visible(False)
            continue
        t   = ts["clock_hour"].values
        mu  = ts[key].values
        std = ts.get(key + "_std", pd.Series(np.zeros(len(mu)))).values
        ma  = pd.Series(mu).rolling(30, min_periods=1).mean().values
        m   = float(np.mean(mu))
        # CI shading (mean ± 1σ across replications)
        ax.fill_between(t, mu - std, mu + std, alpha=0.18, label="±1σ band")
        ax.plot(t, ma, lw=1.8, label="mean (30-pt MA)")
        ax.axhline(cap, color="r", ls="--", lw=1.2, label=f"capacity = {cap}")
        ax.axhline(m,   color="k", ls=":",  lw=1.0, label=f"time-avg = {m:.0f}")
        ax.set_xlabel("clock hour")
        ax.set_ylabel("occupancy")
        ax.set_title(title)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fname, dpi=200)
    plt.close()
    print(f"Saved {fname}")

# full model vs markoc
def plot_markov_vs_sim(base: Params, n_reps: int = 15,
                       fname: str = "mall_markov_vs_sim.png"):
    mp          = markov_params(base)
    ctmc        = ctmc_reference(mp)
    ci_full     = replications_ci(base, n_reps)
    ci_markov   = replications_ci(mp,   n_reps)

    kpis   = ["cashier utilization", "counter utilization",
              "table utilization",   "gate utilization"]
    ctmc_k = ["ctmc cashier utilization", "ctmc counter utilization",
              None,                        None]

    x     = np.arange(len(kpis))
    width = 0.26

    fig, ax = plt.subplots(figsize=(10, 4.5))
    means_full   = [ci_full.loc[k,   "mean"]       for k in kpis]
    err_full     = [ci_full.loc[k,   "half_width"]  for k in kpis]
    means_markov = [ci_markov.loc[k, "mean"]        for k in kpis]
    err_markov   = [ci_markov.loc[k, "half_width"]  for k in kpis]
    ctmc_vals    = [ctmc.get(ck, float("nan")) if ck else float("nan")
                    for ck in ctmc_k]

    ax.bar(x - width, means_full,   width, yerr=err_full,   capsize=4,
           alpha=0.8, label="Full model (sim)")
    ax.bar(x,         means_markov, width, yerr=err_markov, capsize=4,
           alpha=0.8, label="Markov params (sim)")
    ax.scatter(x + width, ctmc_vals, marker="D", color="red", zorder=5,
               label="CTMC analytical")

    ax.set_xticks(x)
    ax.set_xticklabels([k.replace(" utilization", "") for k in kpis])
    ax.set_ylabel("utilization")
    ax.set_title("Full model vs Markov-idealised vs CTMC theory")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(fname, dpi=200)
    plt.close()
    print(f"Saved {fname}")


# =====================Evaluation ==============================
if __name__ == "__main__":
    pd.set_option("display.width", 160)
    base = Params()

    # 1. KPI vs arrival rate lambda (fine grid, 10 reps with CRN)
    print("\n1. arrival rate sweep (fine grid 15-50, 10 reps CRN)")
    df_sweep = plot_arrival_sweep(base, "mall_arrival_sweep.png")

    # 2. Single full run + time series
    print("\n2. single full-day run + occupancy time series")
    sim  = MallSim(base)
    kpis = sim.run()
    print("   KPIs (single run, seed=42):")
    for k, v in kpis.items():
        print(f"    {k:30s} {round(v, 3) if isinstance(v, float) else v}")
    ts_df = mean_time_series(base, n_reps=10)
    plot_time_series(ts_df, base, "mall_time_series.png")

    # 3. Replications: CI table (30 independent seeds)
    print("\n3. replications (20 seeds) --- CI table")
    ci_df = replications_ci(base, n_reps=20)
    print(ci_df[["mean", "half_width", "ci_low", "ci_high"]].round(4))

    # 4. Sweep n_tables with food-court back-pressure from limited seats
    print("\n4. sweep n_tables -- back-pressure effect on counters (tight range 100-300)")
    kpi_list = ["mean sojourn", "counter utilization",
                "counter blocked frac", "table utilization",
                "p renege fc per fc"]
    df_tables = sweep_param(base, "n_tables",
                            list(range(100, 325, 25)),   # 100,125,...,300
                            kpi_list, n_reps=10)
    print(df_tables.round(4))
    plot_n_tables_sweep(df_tables, "mall_sweep_n_tables.png")

    # 5. Sweep: parking capacity
    print("\n5. sweep parking_capacity (fine grid around the transition ~1500)")
    park_kpis = ["p balk", "P(car waits)", "minutes parking full",
                 "parking utilization"]
    park_caps = list(range(1000, 1800, 100))   
    df_park = sweep_param(base, "parking_capacity", park_caps,
                          park_kpis, n_reps=10)
    print(df_park.round(4))
    errorbar_plot(df_park, "parking_capacity",
                  ["p balk", "P(car waits)"],
                  "probability",
                  "mall_sweep_parking.png")

    # 6. Blocking on vs off: effect of limited tables on t_s and counter back-pressure
    print("\n6. blocking ON vs OFF  (n_tables=200 so blocking actually fires)")
    block_kpis = ["mean sojourn", "counter blocked frac",
                  "counter utilization", "table utilization"]
    rows_block = []
    for block in [True, False]:
        p_b  = replace(base, blocking=block, n_tables=200)
        ci_b = replications_ci(p_b, n_reps=15)
        row  = {"blocking": str(block)}
        for k in block_kpis:
            row[k]          = ci_b.loc[k, "mean"]
            row[k + " hw"]  = ci_b.loc[k, "half_width"]
        rows_block.append(row)
        print(f"   blocking={block}: "
              f"mean sojourn={row['mean sojourn']:.1f} min  "
              f"counter blocked={row['counter blocked frac']:.3f}")
    df_block = pd.DataFrame(rows_block)
    plot_blocking_comparison(df_block, "mall_blocking_comparison.png")

    # 7. Markov baseline and comparisons 
    print("\n7. Markov baseline vs full model vs CTMC theory")
    mp   = markov_params(base)
    ctmc = ctmc_reference(mp)
    print("   CTMC analytical:")
    for k, v in ctmc.items():
        print(f"    {k:35s} {v:.4f}")
    ci_markov = replications_ci(mp, n_reps=15)
    print("   Simulation under Markov params (mean ± hw):")
    for k in ["cashier utilization", "counter utilization",
              "table utilization",   "mean sojourn"]:
        m  = ci_markov.loc[k, "mean"]
        hw = ci_markov.loc[k, "half_width"]
        print(f"    {k:30s} {m:.4f} ± {hw:.4f}")
    plot_markov_vs_sim(base, n_reps=10, fname="mall_markov_vs_sim.png")

    # 8. Non-stationarity flat vs hourly profile 
    print("\n8. non-stationarity: flat vs peaked arrival profile")
    # same volume
    t0, t1 = int(base.t_start_hour), int(base.t_start_hour) + int(base.sim_time / 60)
    daily_avg    = sum(base.hourly_profile[t0:t1]) / (t1 - t0)
    flat_profile = tuple([daily_avg if t0 <= h < t1 else 0.0
                          for h in range(24)])
    # same seeds for both cases 
    p_flat  = replace(base, hourly_profile=flat_profile)
    ci_peak = replications_ci(base,  n_reps=15)
    ci_flat = replications_ci(p_flat, n_reps=15)
    print(f"   daily_avg (simulated hours) = {daily_avg:.4f}  "
          f"[was {sum(base.hourly_profile)/24:.4f} with /24 bug]")
    for k in ["mean sojourn", "p balk", "parking utilization",
              "counter utilization", "peak cashier queue"]:
        mp_ = ci_peak.loc[k, "mean"];  mf = ci_flat.loc[k, "mean"]
        print(f"   {k:30s}  peaked={mp_:.3f}  flat={mf:.3f}")

    # a. Critical regime: lamda star summary
    print("\nA. critical λ* from experiment 1 sweep:")
    threshold_rows = df_sweep[df_sweep["P(car waits)"] > 0.01]
    if len(threshold_rows):
        print(f"   λ* (P(car waits) > 1%) ≈ {threshold_rows['arrival_rate'].iloc[0]} cars/min")
    else:
        print("   P(car waits) never exceeded 1% in the sweep range")

    # b. 2D grid  arrival_rate × n_cashiers
    print("\nB. 2-D grid: arrival_rate × n_cashiers (5 reps, CRN)")
    cashier_vals = [30, 40, 50, 60]
    lambda_grid  = list(range(15, 42, 3))           
    crit_kpis    = ["P(car waits)", "peak cashier queue",
                    "minutes parking full", "mean sojourn"]
    grid_rows = []
    for n_c in cashier_vals:
        for lam in lambda_grid:
            p_g   = replace(base, n_cashiers=n_c, arrival_rate=lam)
            df_g  = run_replications(p_g, n_reps=5)
            row   = {"n_cashiers": n_c, "arrival_rate": lam}
            for k in crit_kpis:
                vals    = df_g[k].dropna().values
                row[k]  = float(np.mean(vals))
            grid_rows.append(row)
        print(f"  n_cashiers={n_c} done")
    df_grid = pd.DataFrame(grid_rows)

    # find lambda* (smallest lambda where P(car waits) > 1%) for each cashier count
    print("   Critical λ* (P(car waits) > 1%) per n_cashiers:")
    for n_c in cashier_vals:
        sub   = df_grid[df_grid["n_cashiers"] == n_c]
        above = sub[sub["P(car waits)"] > 0.01]
        lam_s = above["arrival_rate"].iloc[0] if len(above) else "> 40"
        print(f"    n_cashiers={n_c}: λ* ≈ {lam_s}")

    # plot: heatmap of P(car waits) + lambda * curve overlay
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    pivot = df_grid.pivot(index="n_cashiers", columns="arrival_rate",
                          values="P(car waits)")
    im = axes[0].imshow(pivot.values, aspect="auto", origin="lower",
                        vmin=0, vmax=1, cmap="RdYlGn_r",
                        extent=[lambda_grid[0]-1, lambda_grid[-1]+1,
                                cashier_vals[0]-5,  cashier_vals[-1]+5])
    plt.colorbar(im, ax=axes[0], label="P(car waits)")
    axes[0].set_xlabel("arrival rate λ (cars/min)")
    axes[0].set_ylabel("n_cashiers")
    axes[0].set_title("P(car waits): green = no congestion, red = congestion")
    axes[0].set_yticks(cashier_vals)

    # lambda* curve on right panel
    for n_c in cashier_vals:
        sub  = df_grid[df_grid["n_cashiers"] == n_c]
        axes[1].plot(sub["arrival_rate"], sub["P(car waits)"],
                     "o-", label=f"{n_c} cashiers")
    axes[1].axhline(0.01, color="k", ls="--", lw=1, label="1 % threshold")
    axes[1].set_xlabel("arrival rate λ (cars/min)")
    axes[1].set_ylabel("P(car waits)")
    axes[1].set_title("Critical curve: P(car waits) vs λ by n_cashiers")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("mall_cashier_grid.png", dpi=200)
    plt.close()
    print("Saved mall_cashier_grid.png")

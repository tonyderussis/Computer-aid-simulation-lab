"""Lab 2-3-4: 

Strategy for steady-state simulation and confidence intervals:

  1. warm-up removed with MSER-5 on the number of busy taxis
  2. the post-warm-up series is split in batches; batches are merged in pairs
     until the lag-1 autocorrelation is between [-0.20, 0.20]
  3. a linear trend test on the batch means (trend_p): if
     trend_p < 0.05 the run is not stationary and the CI cannot be trusted

in case of time dependent the simulation must be run with replication
"""

import dataclasses
import heapq
import itertools
import os
import random
from collections import deque, namedtuple
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import osmnx as ox
import pandas as pd
from scipy import stats as sps
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from shapely.geometry import Point


# Road network and distances


GRAPH_FILE = "turin.graphml"
if not os.path.exists(GRAPH_FILE):  # download only the first time
    G = ox.graph_from_place("Torino, Piemonte, Italy", network_type="drive")
    G = ox.project_graph(G)
    ox.save_graphml(G, GRAPH_FILE)
G = ox.load_graphml(GRAPH_FILE)
G = ox.truncate.largest_component(G, strongly=True)
print(f"{G.number_of_nodes()} nodes, {G.number_of_edges()} edges")


# compute the shortest-path distances in metres (directed, weight = 'length')
class DistanceOracle:


    def __init__(self, graph, chunk: int = 256):
        self.nodes = list(graph.nodes)
        self.index = {n: i for i, n in enumerate(self.nodes)}
        n = len(self.nodes)

        # keep the shortest of parallel edges (MultiDiGraph)
        best = {}
        for u, v, data in graph.edges(data=True):
            if u == v:
                continue
            key = (self.index[u], self.index[v])
            w = max(float(data.get("length", 1.0)), 1e-6) # for scipy criteria for the lenght
            if w < best.get(key, float("inf")):
                best[key] = w
        rows = np.fromiter((k[0] for k in best), dtype=np.int32, count=len(best))
        cols = np.fromiter((k[1] for k in best), dtype=np.int32, count=len(best))
        vals = np.fromiter(best.values(), dtype=np.float64, count=len(best))
        csr = csr_matrix((vals, (rows, cols)), shape=(n, n))

        self.D = np.empty((n, n), dtype=np.float32)  # for making the turin's map more computational efficient 
        for s in range(0, n, chunk):
            idx = np.arange(s, min(s + chunk, n))
            self.D[idx] = dijkstra(csr, directed=True, indices=idx)
        print(f"Distance matrix ready: {n}x{n} ({self.D.nbytes / 1e6:.0f} MB)")

    def dist(self, a, b) -> float:
        if a == b:
            return 0.0
        return float(self.D[self.index[a], self.index[b]])


ORACLE = DistanceOracle(G)

# Nearest graph node to a coordinate lat/lon point
def to_node(graph, lat, lon):
  
    pt, _ = ox.projection.project_geometry(
        Point(lon, lat), crs="EPSG:4326", to_crs=graph.graph["crs"])
    return ox.distance.nearest_nodes(graph, X=pt.x, Y=pt.y)


HOTSPOT_NAMES = [
    "Stazione Torino Lingotto, Torino, Italy",
    "Porta Susa, Torino, Italy",
    "Porta Nuova, Torino, Italy",
    "Piazza Vittorio Veneto, Torino, Italy",
    "Turin Caselle Airport, Torino, Italy",
    "Piazza Castello, Torino, Italy",
    "Piazza San Carlo, Torino, Italy",
    "Piazza Gran Madre, Torino, Italy",
    "Mauriziano Hospital, Torino, Italy",
    "Sant'Anna Hospital, Torino, Italy",
]
HOTSPOT_LAT_LON = [ox.geocode(name) for name in HOTSPOT_NAMES]


# Model defintion: Parameters and events

@dataclass
class Params:
    n_taxis: int = 50
    graph: object = G
    n_stands: int = 10
    stand_capacity: int = 5
    arrival_rate: float = 60         # users / hour set the number of user to go, for simulation 30, 60, 90 to change
    p_phone: float = 0.5
    p_hotspots: float = 0.6
    taxi_speed: float = 17.5            # km/h
    walk_speed: float = 5.0             # km/h
    max_wait: float = 15.0              # min
    max_walk: float = 1000              # m
    rebalance_period: float = 10.0      # min
    rebalance_fraction: float = 0.2
    sim_time: float = 1000              # min
    warmup: float = 0.0                 # only used by Stats.summary()
    seed: int = 42                      # cit. the answer to the universe
    hotspots_lat_lon: tuple = tuple(HOTSPOT_LAT_LON)
    time_dependent: bool = False
    sample_period: float = 1.0          # min, sampling of the number of busy taxis


class TaxiState(Enum):
    idle_stand = 0
    idle_roaming = 1
    pick = 2
    busy = 3
    stand = 4
    rebalancing = 5


_IDLE_STATES = frozenset({TaxiState.idle_stand, TaxiState.idle_roaming})


@dataclass
class Taxi:
    id: int
    pos: object                         # graph node id
    state: TaxiState = TaxiState.idle_stand
    stand_id: Optional[int] = None


@dataclass
class Stand:
    id: int
    pos: object                         
    capacity: int
    incoming: int
    taxis: list = field(default_factory=list)
    queue: deque = field(default_factory=deque)


@dataclass
class User:
    id: int
    t_arrival: float
    origin: object
    destination: object
    mode: str                           # "phone" or "stand"
    t_pickup: Optional[float] = None
    t_at_stand: Optional[float] = None
    t_assigned: Optional[float] = None
    walk_dist: float = 0.0
    served: bool = False
    pick_pos: Optional[object] = None
    done: bool = False
    assigned: bool = False


class EventType(Enum):
    user_arrival = 0
    pickup_done = 1                     # taxi reaches user
    trip_end = 2                        # taxi reaches destination
    stand_arrival = 3                   # taxi reaches stand 
    user_renege = 4                     # user gives up waiting
    rebalance = 5
    sample = 6


@dataclass(order=True)
class Event:
    time: float
    seq: int
    type: EventType = field(compare=False)
    data: dict = field(compare=False, default_factory=dict)


# Statistics

# state of the user could be lost or served 
#   wait  = arrival -> pickup (includes taxi driving / user walking)
#   qwait = arrival -> taxi assigned (pure queueing delay, what M/G/c predicts)
UserRecord = namedtuple("UserRecord", "t mode served wait qwait walk reason")


def _mean(x) -> float:
    return float(np.mean(x)) if len(x) else float("nan")


def _ratio(a, b) -> float:
    return a / b if b else float("nan")


class Stats:
    def __init__(self, params: Params):
        self.n_taxis = params.n_taxis
        self.warmup = params.warmup
        self.users: list[UserRecord] = []
        self.service = []                   # (t_arrival, assignment -> drop-off time)
        self.trip_lengths = []
        self.km_loaded = 0.0
        self.empty_km = 0.0
        self.last_t = 0.0
        self.busy_area = 0.0
        self.idle_area = 0.0

    def update_time(self, t: float, n_busy: int, n_idle: int) -> None:
        t_start = max(self.last_t, self.warmup)
        if t > t_start:
            dt = t - t_start
            self.busy_area += n_busy * dt
            self.idle_area += n_idle * dt
        self.last_t = t

    def record_user(self, user: User, reason: Optional[str] = None) -> None:
        s = user.served
        self.users.append(UserRecord(
            t=user.t_arrival, mode=user.mode, served=s,
            wait=user.t_pickup - user.t_arrival if s else np.nan,
            qwait=user.t_assigned - user.t_arrival if s else np.nan,
            walk=user.walk_dist, reason=reason))

    def record_service(self, user: User, t_end: float) -> None:
        self.service.append((user.t_arrival, t_end - user.t_assigned))

    def record_distance(self, km: float, loaded: bool) -> None:
        if loaded:
            self.km_loaded += km
            self.trip_lengths.append(km)
        else:
            self.empty_km += km


# no confidence time reported in stats
    def summary(self, params: Params) -> dict:
        T = params.sim_time - self.warmup
        u = [r for r in self.users if r.t >= self.warmup]
        served = [r for r in u if r.served]
        phone = [r for r in u if r.mode == "phone"]
        stand = [r for r in u if r.mode == "stand"]
        service = [s for t, s in self.service if t >= self.warmup]
        return {
            "availability rate": _ratio(len(served), len(u)),
            "availability phone": _ratio(sum(r.served for r in phone), len(phone)),
            "availability stand": _ratio(sum(r.served for r in stand), len(stand)),
            "lost walk": _ratio(sum(r.reason == "walk" for r in u), len(u)),
            "lost renege": _ratio(sum(r.reason == "renege" for r in u), len(u)),
            "mean wait": _mean([r.wait for r in served]),
            "mean queue wait": _mean([r.qwait for r in served]),
            "mean walk": _mean([r.walk for r in served if r.mode == "stand"]),
            "taxi utilization": _ratio(self.busy_area, self.n_taxis * T),
            "mean idle taxis": _ratio(self.idle_area, T),
            "mean trip length": _mean(self.trip_lengths),
            "empty km ratio": _ratio(self.empty_km, self.km_loaded + self.empty_km),
            "mean service time": _mean(service),          # assignment -> drop-off
            "mean occupation time": _ratio(self.busy_area, len(served)),  # incl. return
        }


# Simulation

class TaxiSim:
    def __init__(self, p: Params):
        self.p = p
        self.rng = random.Random(p.seed)
        self.t = 0.0
        self.FES = []                       # future event set
        self._seq = itertools.count()
        self.stats = Stats(p)
        self.oracle = ORACLE
        self.taxis: list[Taxi] = []
        self.stands: list[Stand] = []
        self.pending = deque()              # phone users waiting for a taxi
        self._uid = itertools.count()
        self.ts_t = []                      # sampling times
        self.ts_busy = []                   # number of non-idle taxis in each sample
        self._init_city()

    # ---- setup ----

    def _init_city(self):
        g = self.p.graph
        self.nodes = self.oracle.nodes
        xy = np.array([[g.nodes[n]["x"], g.nodes[n]["y"]] for n in self.nodes])
        self.hotspots_nodes = [to_node(g, lat, lon) for lat, lon in self.p.hotspots_lat_lon]
        hs_xy = np.array([[g.nodes[h]["x"], g.nodes[h]["y"]] for h in self.hotspots_nodes])

        # gaussian spots around the hotspots, used for the origin samples
        scale = 1500.0
        d2 = ((xy[:, None, :] - hs_xy[None, :, :]) ** 2).sum(axis=2)
        w = np.exp(-d2 / (2 * scale ** 2)).sum(axis=1)
        self.hotspot_cum_weights = list(itertools.accumulate((w / w.sum()).tolist()))

        stand_nodes = self.hotspots_nodes[: self.p.n_stands]
        n_extra = self.p.n_stands - len(stand_nodes)
        if n_extra > 0:
            taken = set(stand_nodes)
            candidates = [n for n in self.nodes if n not in taken]
            stand_nodes += self.rng.sample(candidates, n_extra)

        self.stands = [
            Stand(id=i, pos=node, capacity=self.p.stand_capacity, incoming=0)
            for i, node in enumerate(stand_nodes)
        ]

        self.taxis = []
        for k in range(self.p.n_taxis):
            taxi = Taxi(id=k, pos=None)
            for offset in range(len(self.stands)):
                stand = self.stands[(k + offset) % len(self.stands)]
                if len(stand.taxis) < stand.capacity:
                    taxi.pos = stand.pos
                    taxi.state = TaxiState.idle_stand
                    taxi.stand_id = stand.id
                    stand.taxis.append(taxi.id)
                    break
            if taxi.pos is None:
                # all stands are full: start roaming at a random node
                taxi.pos = self.rng.choice(self.nodes)
                taxi.state = TaxiState.idle_roaming
            self.taxis.append(taxi)
        self.stand_demand = [0.0] * len(self.stands)

# handlers 
    # schedule an event in the future
    def schedule(self, delay: float, etype: EventType, **data):
        heapq.heappush(self.FES, Event(self.t + delay, next(self._seq), etype, data))

    def dist(self, a, b) -> float:
        return self.oracle.dist(a, b)

    #minute for travelling
    def travel_time(self, a, b, speed) -> float:
       
        return (self.dist(a, b) / (speed * 1000)) * 60
    
    # sample the origin of a user, with hotspots' highest probabibility
    def sample_origin(self):
        if self.rng.random() < self.p.p_hotspots:
            return self.rng.choices(self.nodes, cum_weights=self.hotspot_cum_weights, k=1)[0]
        return self.rng.choice(self.nodes)

    def sample_destination(self, origin):
        while True:
            dest = self.rng.choice(self.nodes)
            if dest != origin:
                return dest
            
    # arrival rate user in hour considering if it is time dependent or not
    def current_arrival_rate(self, t: float) -> float:
        if not self.p.time_dependent:
            return self.p.arrival_rate
        hour = (t / 60.0) % 24
        base = self.p.arrival_rate
        if 7 <= hour < 10 or 17 <= hour < 20:
            return base * 1.8
        if 0 <= hour < 5:
            return base * 0.3
        return base
    
    # user arrival compliant to the poisson disstribution
    def next_arrival_delay(self) -> float:
        if not self.p.time_dependent:
            return self.rng.expovariate(self.p.arrival_rate / 60.0)
        lam_max = self.p.arrival_rate * 1.8 / 60.0
        t = self.t
        while True:
            t += self.rng.expovariate(lam_max)
            if self.rng.random() <= self.current_arrival_rate(t) / 60.0 / lam_max:
                return t - self.t
            
    # nearest taxi in idle state to the user pos 
    def nearest_idle_taxi(self, pos) -> Optional[Taxi]:
        best, best_d = None, float("inf")
        for taxi in self.taxis:
            if taxi.state in _IDLE_STATES:
                d = self.dist(taxi.pos, pos)
                if d < best_d:
                    best, best_d = taxi, d
        return best

    # nearest stand to the user pos, considering if it needs free space or not
    def nearest_stand(self, pos, need_free_space=False) -> Optional[Stand]:
        best, best_d = None, float("inf")
        for stand in self.stands:
            if need_free_space and len(stand.taxis) + stand.incoming >= stand.capacity:
                continue
            d = self.dist(pos, stand.pos)
            if d < best_d:
                best, best_d = stand, d
        return best

    
    @staticmethod
    # FIFS for the user who is waiting, skipping the reneged ones
    def _next_waiting(queue: deque) -> Optional[User]:
        while queue:
            user = queue.popleft()
            if not user.done and not user.assigned:
                return user
        return None

    # return (n_busy, n_idle)
    def _count_taxis(self):
        n_idle = sum(1 for t in self.taxis if t.state in _IDLE_STATES)
        return len(self.taxis) - n_idle, n_idle

    # taxi sent to pick up a user
    def _assign(self, taxi: Taxi, user: User, delay: float):
        if taxi.state == TaxiState.idle_stand:
            self.stands[taxi.stand_id].taxis.remove(taxi.id)
            taxi.stand_id = None
        taxi.state = TaxiState.pick
        user.assigned = True
        user.t_assigned = self.t
        self.stats.record_distance(self.dist(taxi.pos, user.pick_pos) / 1000, loaded=False)
        self.schedule(delay, EventType.pickup_done, taxi=taxi, user=user)

    # ---- event handlers ----

    # arrival of a user, schedule the next arrival and create the user object
    def on_user_arrival(self, ev: Event):
        self.schedule(self.next_arrival_delay(), EventType.user_arrival)
        origin = self.sample_origin()
        user = User(id=next(self._uid), t_arrival=self.t, origin=origin,
                    destination=self.sample_destination(origin),
                    mode="phone" if self.rng.random() < self.p.p_phone else "stand")
        if user.mode == "phone":
            self._handle_phone_user(user)
        else:
            self._handle_stand_user(user)

    # handle the user who called by phone, if there is a taxi available assign it, otherwise add to pending queue
    def _handle_phone_user(self, user: User):
        user.pick_pos = user.origin
        taxi = self.nearest_idle_taxi(user.origin)
        if taxi is not None:
            self._assign(taxi, user, self.travel_time(taxi.pos, user.origin, self.p.taxi_speed))
            return
        self.pending.append(user)
        self.schedule(self.p.max_wait, EventType.user_renege, user=user)
    
    # handle the user who is at a stand, if the walk distance is too long mark as done, otherwise assign a taxi if available or add to the stand queue
    def _handle_stand_user(self, user: User):
        stand = self.nearest_stand(user.origin)
        user.walk_dist = self.dist(user.origin, stand.pos)
        if user.walk_dist > self.p.max_walk:
            user.done = True
            self.stats.record_user(user, reason="walk")
            return
        user.pick_pos = stand.pos
        walk_time = self.travel_time(user.origin, stand.pos, self.p.walk_speed)
        user.t_at_stand = self.t + walk_time
        self.stand_demand[stand.id] += 1

        if stand.taxis:
            self._assign(self.taxis[stand.taxis[0]], user, walk_time)
        else:
            stand.queue.append(user)
            self.schedule(walk_time + self.p.max_wait, EventType.user_renege, user=user)

    # taxi reaches the user, mark the user as served and schedule the trip to the destination
    def on_pickup_done(self, ev: Event):
        taxi, user = ev.data["taxi"], ev.data["user"]
        user.served, user.t_pickup, user.done = True, self.t, True
        self.stats.record_user(user)

        taxi.pos = user.pick_pos
        taxi.state = TaxiState.busy
        self.stats.record_distance(self.dist(user.pick_pos, user.destination) / 1000, loaded=True)
        self.schedule(self.travel_time(user.pick_pos, user.destination, self.p.taxi_speed),
                      EventType.trip_end, taxi=taxi, user=user)
    
    # taxi reaches the destination, mark the user as served and schedule the next event for the taxi, either assign a new user or go to the nearest stand
    def on_trip_end(self, ev: Event):
        taxi, user = ev.data["taxi"], ev.data["user"]
        taxi.pos = user.destination
        self.stats.record_service(user, self.t)

        nxt = self._next_waiting(self.pending)
        if nxt is not None:
            self._assign(taxi, nxt, self.travel_time(taxi.pos, nxt.pick_pos, self.p.taxi_speed))
            return
        stand = self.nearest_stand(taxi.pos, need_free_space=True)
        if stand is None:
            taxi.state = TaxiState.idle_roaming
            return
        taxi.state = TaxiState.stand
        stand.incoming += 1
        self.stats.record_distance(self.dist(taxi.pos, stand.pos) / 1000, loaded=False)
        self.schedule(self.travel_time(taxi.pos, stand.pos, self.p.taxi_speed),
                      EventType.stand_arrival, taxi=taxi, stand=stand)

    # taxi reaches the stand, mark the taxi as idle and assign a new user if available, otherwise add the taxi to the stand's list of taxis
    def on_stand_arrival(self, ev: Event):
        taxi, stand = ev.data["taxi"], ev.data["stand"]
        stand.incoming -= 1
        taxi.pos = stand.pos

        user = self._next_waiting(stand.queue)
        if user is not None:
            self._assign(taxi, user, max(0.0, user.t_at_stand - self.t))
            return
        nxt = self._next_waiting(self.pending)
        if nxt is not None:
            self._assign(taxi, nxt, self.travel_time(taxi.pos, nxt.pick_pos, self.p.taxi_speed))
            return 
        stand.taxis.append(taxi.id)
        taxi.stand_id = stand.id
        taxi.state = TaxiState.idle_stand

    def on_user_renege(self, ev: Event):
        user = ev.data["user"]
        if user.done or user.assigned:
            return
        # the user stays in its deque and is skipped later by _next_waiting
        user.done = True
        self.stats.record_user(user, reason="renege")

    # rebalance the taxi among the taxi moving them from stand more capable to the less ones
    def on_rebalance(self, ev: Event):
        self.schedule(self.p.rebalance_period, EventType.rebalance)
        if self.p.rebalance_fraction <= 0.0:
            return
        
        total_demand = sum(self.stand_demand)
        if total_demand == 0:
            return

        # taxis currently at or heading to each stand
        have = [len(s.taxis) + s.incoming for s in self.stands]
        n_idle = sum(have)

        # target proportional to recent demand, capped by capacity
        target = [min(s.capacity, round(n_idle * d / total_demand))
                  for s, d in zip(self.stands, self.stand_demand)]
        balance = [h - t for h, t in zip(have, target)]    # >0 surplus, <0 deficit

        max_moves = max(1, int(self.p.rebalance_fraction * self.p.n_taxis))
        for _ in range(max_moves):
            src_id = max(range(len(balance)), key=lambda i: balance[i])
            dst_id = min(range(len(balance)), key=lambda i: balance[i])
            src, dst = self.stands[src_id], self.stands[dst_id]
            if balance[src_id] <= 0 or balance[dst_id] >= 0 or not src.taxis:
                break
            if len(dst.taxis) + dst.incoming >= dst.capacity:
                balance[dst_id] = 0
                continue

            # move one parked taxi from the surplus stand to the deficit stand
            taxi = self.taxis[src.taxis.pop()]
            taxi.state, taxi.stand_id = TaxiState.rebalancing, None
            dst.incoming += 1
            self.stats.record_distance(self.dist(taxi.pos, dst.pos) / 1000.0, loaded=False)
            self.schedule(self.travel_time(taxi.pos, dst.pos, self.p.taxi_speed),
                          EventType.stand_arrival, taxi=taxi, stand=dst)
            balance[src_id] -= 1
            balance[dst_id] += 1

        # forget half of the old demand (exponential smoothing)
        self.stand_demand = [d * 0.5 for d in self.stand_demand]
    
    # sample the number of busy taxis and schedule the next one
    def on_sample(self, ev: Event):
        n_busy, _ = self._count_taxis()
        self.ts_t.append(self.t)
        self.ts_busy.append(n_busy)
        self.schedule(self.p.sample_period, EventType.sample)

    # ---- main loop ----

    def run(self) -> dict:
        self.schedule(0.0, EventType.user_arrival)
        self.schedule(self.p.rebalance_period, EventType.rebalance)
        self.schedule(0.0, EventType.sample)
        handlers = {
            EventType.user_arrival: self.on_user_arrival,
            EventType.pickup_done: self.on_pickup_done,
            EventType.trip_end: self.on_trip_end,
            EventType.stand_arrival: self.on_stand_arrival,
            EventType.user_renege: self.on_user_renege,
            EventType.rebalance: self.on_rebalance,
            EventType.sample: self.on_sample,
        }
        while self.FES:
            ev = heapq.heappop(self.FES)
            if ev.time > self.p.sim_time:
                break
            n_busy, n_idle = self._count_taxis()
            self.stats.update_time(ev.time, n_busy, n_idle)
            self.t = ev.time
            handlers[ev.type](ev)
        n_busy, n_idle = self._count_taxis()
        self.stats.update_time(self.p.sim_time, n_busy, n_idle)
        # free the memory held by the events that were never executed
        self.FES.clear()
        self.pending.clear()
        for s in self.stands:
            s.queue.clear()
        return self.stats.summary(self.p)


# Output : warm-up (from mser5) + batch means on one long run 

# half width of the t-student test 
def t_half_width(std, n, alpha=0.05):
    return sps.t.ppf(1 - alpha / 2, n - 1) * std / np.sqrt(n)

# take the average of 5 annd pick the number of groups which minimises the variance of the tail divided by the length of the tail
def mser5(x) -> int:

    x = np.asarray(x, dtype=float)
    m = len(x) // 5
    b = x[: 5 * m].reshape(m, 5).mean(axis=1)
    rev = b[::-1]
    L = np.arange(1, m + 1)                     # tail lengths
    s1, s2 = np.cumsum(rev), np.cumsum(rev ** 2)
    mser = (s2 / L - (s1 / L) ** 2) / L
    d = m - L                                   # number of groups cut
    ok = d <= m // 2
    return int(d[ok][np.argmin(mser[ok])]) * 5


def _lag1(v) -> float:
    v = np.asarray(v, dtype=float) - np.mean(v)
    den = float((v * v).sum())
    return float((v[:-1] * v[1:]).sum() / den) if den > 0 else 0.0


# batches are merged in pairs for make the lag_1 (autocorrelation more stable)
def batch_means(x, n_batches=40, min_batches=10, max_lag1=0.2, alpha=0.05) -> dict:
    x = np.asarray(x, dtype=float)
    k = n_batches
    while True:
        b = len(x) // k
        means = x[: b * k].reshape(k, b).mean(axis=1)
        lag1 = _lag1(means)
        if abs(lag1) <= max_lag1 or k // 2 < min_batches:
            break
        k //= 2
    m = float(means.mean())
    h = float(t_half_width(means.std(ddof=1), k, alpha))
    trend_p = sps.linregress(np.arange(k), means).pvalue if means.std() > 0 else 1.0
    return {"mean": m, "half_width": h, "ci_low": m - h, "ci_high": m + h,
            "rel_hw": h / abs(m) if m else np.nan, "lag1": lag1,
            "trend_p": trend_p, "n_batches": k, "n_obs": len(x)}


def steady_state_series(sim: TaxiSim, t0: float, t1: float) -> dict:
    users = sorted((r for r in sim.stats.users if t0 <= r.t <= t1), key=lambda r: r.t)
    served = [r for r in users if r.served]
    ts_t, busy = np.array(sim.ts_t), np.array(sim.ts_busy, dtype=float)
    keep = (ts_t >= t0) & (ts_t <= t1)
    return {
        "availability rate":  [r.served for r in users],
        "availability phone": [r.served for r in users if r.mode == "phone"],
        "availability stand": [r.served for r in users if r.mode == "stand"],
        "lost walk":          [r.reason == "walk" for r in users],
        "lost renege":        [r.reason == "renege" for r in users],
        "mean wait":          [r.wait for r in served],
        "wait prob":       [r.qwait > 1e-9 for r in served if r.mode == "phone"],  
        "mean queue wait":    [r.qwait for r in served if r.mode == "phone"],
        "taxi utilization":   busy[keep] / sim.p.n_taxis,
    }


def window_service(sim: TaxiSim, t0: float, t1: float) -> np.ndarray:
    return np.array([s for t, s in sim.stats.service if t0 <= t <= t1])

# E[S] for Erlang / M/G/c : mean busy taxis / served throughput."""

def occupation_time(sim: TaxiSim, t0: float, t1: float) -> float:
    ts_t = np.array(sim.ts_t)
    busy = np.array(sim.ts_busy, dtype=float)[(ts_t >= t0) & (ts_t <= t1)].mean()
    n_served = sum(1 for r in sim.stats.users if r.served and t0 <= r.t <= t1)
    return busy / (n_served / (t1 - t0))


Estimate = namedtuple("Estimate", "table summary sim t_warm t_end")

# One long run -> MSER-5 warm-up -> batch-means CI; with tail which drop the users haven't arrived yet

# use ts_busy of all taxis which are not in idle for calculatre the t_warm (i can do it also with the wait time)
def estimate(p: Params, n_batches=40, t_warm=None, tail=60.0) -> Estimate:
    if p.time_dependent:
        raise ValueError("time_dependent=True has no steady state: use replications of one day")
    sim = TaxiSim(dataclasses.replace(p, warmup=0.0))
    summary = sim.run()
    if t_warm is None:
        t_warm = sim.ts_t[mser5(sim.ts_busy)]
    t_end = p.sim_time - tail
    rows = {}
    for name, x in steady_state_series(sim, t_warm, t_end).items():
        if len(x) >= 2 * n_batches:
            rows[name] = batch_means(x, n_batches)
    table = pd.DataFrame(rows).T
    table["batch_min"] = (t_end - t_warm) / table["n_batches"].astype(float)
    return Estimate(table, summary, sim, t_warm, t_end)

#vary with orher parameters 
def sweep_param(base: Params, field: str, values, kpis, extra, n_batches= 40):
    rows = []
    for v in values:
        e = estimate(dataclasses.replace(base, **{field: v}), n_batches)
        row = {field: v, "t_warm": e.t_warm}
        for k in kpis:
            row[k] = e.table.loc[k, "mean"]
            row[k + " hw"] = e.table.loc[k, "half_width"]
        for k in extra:
            row[k] = e.summary[k]
        rows.append(row)
        print(f"  {field}={v} done")
    return pd.DataFrame(rows)

# vary the fleet size
def sweep(base: Params, sizes, kpis, n_batches=40) -> pd.DataFrame:
    rows = []
    for n in sizes:
        e = estimate(dataclasses.replace(base, n_taxis=n), n_batches)
        row = {"n_taxis": n, "t_warm": e.t_warm,
               "ES": occupation_time(e.sim, e.t_warm, e.t_end),
               "cv2 service": cv_squared(window_service(e.sim, e.t_warm, e.t_end))}
        for k in kpis:
            if k in e.table.index:
                row[k] = e.table.loc[k, "mean"]
                row[k + " hw"] = e.table.loc[k, "half_width"]
                row[k + " lag1"] = e.table.loc[k, "lag1"]
        rows.append(row)
        print(f"  n_taxis={n} done (t_warm={e.t_warm:.0f} min)")
    return pd.DataFrame(rows)

# Squared coefficient of variation

def cv_squared(x) -> float:
    x = np.asarray(x, dtype=float)
    return x.var(ddof=1) / x.mean() ** 2 if len(x) > 1 and x.mean() > 0 else 0.0


# Theoretical references (Erlang B and C, M/G/c)

def erlang_b(c: int, a: float) -> float:
    b = 1.0
    for k in range(1, c + 1):
        b = a * b / (k + a * b)
    return b


def erlang_c(c: int, a: float) -> float:
    b = erlang_b(c, a)
    rho = a / c
    return  b / (1 - rho * (1 - b)) if rho < 1 else 1.0

# theoretical mean waiting time in queue for mgc
def mgc_mean_wait(c: int, lam: float, ES: float, cv2: float) -> float:
    a = lam * ES
    wq_mmc = erlang_c(c, a) * ES / (c - a)
    return (1 + cv2) / 2 * wq_mmc

# return the paramenters of erlang 
def _erlang_fit(x, k=None):
    x = np.sort(np.asarray(x, dtype=float))
    m = x.mean()
    cv2 = x.var(ddof=1) / m ** 2
    if k is None:
        k = max(1, int(round(1 / cv2)))
    return x, m, cv2, k, m / k          # k estimated from the data

# qq plot for the erlang distribution, with optional k parameter
def qq_erlang(x, k=None, title="", ax=None):
    x, m, cv2, k, scale = _erlang_fit(x, k)
    n = len(x)
    probs = (np.arange(1, n + 1) - 0.5) / n
    theo = sps.gamma.ppf(probs, a=k, scale=scale)        # theoretical quantiles

    ax = ax or plt.gca()
    ax.scatter(theo, x, s=6, alpha=0.5)
    lim = [0, max(theo.max(), x.max())]
    ax.plot(lim, lim, "r--", label="y = x")
    ax.set_xlabel(f"Erlang-{k} quantiles")
    ax.set_ylabel("sample quantiles")
    ax.set_title(f"{title}  (mean={m:.1f}, cv²={cv2:.2f}, k={k})")
    ax.legend()
    return k

# chi2 for erlang distribution, with optional k parameter and number of bins
def chi2_erlang(x, k=None, n_bins=None):
    k_estimated = k is None
    x, _, cv2, k, scale = _erlang_fit(x, k)
    n = len(x)

    n_bins = n_bins or max(5, min(int(np.sqrt(n)), n // 5))     # expected count >= 5 per bin
    edges = sps.gamma.ppf(np.linspace(0, 1, n_bins + 1), a=k, scale=scale)
    edges[0], edges[-1] = 0.0, np.inf

    obs, _ = np.histogram(x, bins=edges)
    exp = np.full(n_bins, n / n_bins)

    n_params = 2 if k_estimated else 1      # mean always estimated, k too if estimated
    stat, p_value = sps.chisquare(obs, exp, ddof=n_params)
    dof = n_bins - 1 - n_params
    return {"k": k, "bins": n_bins, "chi2": stat, "dof": dof, "p_value": p_value, "cv2": cv2}

# plots
def plot_queue_wait(fname="queue_wait_vs_lambda.png"):
    lams = [30, 60, 90, 120, 150, 180, 210, 240]
    rows = []
    for lam in lams:
        res = TaxiSim(Params(arrival_rate=lam)).run()
        rows.append({"lambda": lam, **res})
    df_lam = pd.DataFrame(rows)

    plt.figure(figsize=(6, 4))
    plt.plot(df_lam["lambda"], df_lam["mean queue wait"], "o-")
    plt.xlabel("arrival rate lambda (users/h)")
    plt.ylabel("mean queue wait (min)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fname, dpi=200)

# Simulated KPI(s) with 95% CI vs fleet size, optionally with a theoretical curve.

def errorbar_plot(df, x, series, ylabel, fname, ref=None):
    plt.figure(figsize=(6, 4))
    for s in series:
        plt.errorbar(df[x], df[s], yerr=df[s + " hw"], marker="o", capsize=3, label=s)
    if ref is not None:
        plt.plot(df[x], df[ref], "r-s", label=ref)
    plt.xlabel("Fleet size")
    plt.ylabel(ylabel)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fname, dpi=200)
    plt.close()

def plot_erlang_c(df, fname="erlang_c_comparison.png"):
    plt.figure(figsize=(6,4))

    # left: simulation (95% CI) vs theory
    plt.errorbar(df["n_taxis"], df["wait prob"], yerr=df["wait prob hw"],
                marker="o", capsize=3, label="Simulation (95% CI)")
    plt.plot(df["n_taxis"], df["Erlang C"], "r-s", label="Erlang C")
    plt.xlabel("Fleet size")
    plt.ylabel("P(wait > 0)")
    plt.grid(alpha=0.3);

    plt.tight_layout()
    plt.savefig(fname, dpi=200)
    plt.close()

def plot_rebalancing(df, fname="sweep_rebalancing.png"):
    x = df["rebalance_fraction"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for k in ["availability rate", "availability stand"]:
        ax[0].errorbar(x, df[k], yerr=df[k + " hw"], marker="o", capsize=3, label=k)
    ax[0].set(xlabel="rebalance fraction", ylabel="availability"); ax[0].legend()
    ax[1].errorbar(x, df["mean wait"], yerr=df["mean wait hw"], marker="o", capsize=3)
    ax[1].set(xlabel="rebalance fraction", ylabel="mean wait (min)")
    ax[2].plot(x, df["empty km ratio"], "o-", label="empty km ratio (cost)")
    ax[2].plot(x, df["taxi utilization"], "s-", label="taxi utilization")
    ax[2].set(xlabel="rebalance fraction"); ax[2].legend()
    for a in ax: a.grid(alpha=0.3)
    plt.tight_layout(); 
    plt.savefig(fname, dpi=200); 
    plt.close()


def plot_busy_series(e, xmax=1500, fname="busy_series.png"):
    t, b = np.array(e.sim.ts_t), np.array(e.sim.ts_busy)
    ma = pd.Series(b).rolling(60, min_periods=1).mean()
    m = b[t >= e.t_warm].mean()
    plt.figure(figsize=(9, 3.5))
    plt.plot(t, b, lw=0.4, alpha=0.5, label="busy taxis")
    plt.plot(t, ma, label="60-min moving average")
    plt.axvline(e.t_warm, color="r", ls="--", label=f"warm-up (MSER-5) = {e.t_warm:.0f} min")
    plt.axhline(m, color="k", ls=":", label=f"steady-state mean = {m:.1f}")
    plt.xlim(0, xmax); plt.xlabel("time (min)"); plt.ylabel("busy taxis")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout(); plt.savefig(fname, dpi=200); plt.close()

# Experiments

if __name__ == "__main__":
    # first, run the simulation with different arrival rates to see how the system behaves in default configuration
    n_users = [30, 60, 90, 120, 150, 180, 210, 240]
    for lam in n_users:
        default = Params(arrival_rate=lam)
        sim_default = TaxiSim(default)
        res_default = sim_default.run()
        print (f"Arrival rate {lam}: {res_default}\n")
    plot_queue_wait()
    
    pd.set_option("display.width", 160)
    SIM_TIME = 80000       # baseline steady-state study (min)
    SWEEP_TIME = 20000     # one run per fleet size in the sweeps (min)
    LAM = Params().arrival_rate / 60.0

    # 1. baseline: warm-up + batch means 
    base = Params(sim_time=SIM_TIME)
    e = estimate(base)
    print(f"\n1. baseline, warm-up (MSER-5) = {e.t_warm:.0f} min")
    print(e.table[["mean", "half_width", "rel_hw", "lag1", "trend_p",
                   "n_batches", "batch_min"]].round(4))
    print("other KPIs (whole run, point estimates):")
    for k in ["taxi utilization", "mean idle taxis", "mean trip length",
              "empty km ratio", "mean walk", "mean occupation time"]:
        print(f"  {k:22s} {e.summary[k]:.3f}")

    # 2. distribution fit (reuses the baseline run) 
    ta = np.sort([r.t for r in e.sim.stats.users if e.t_warm <= r.t <= e.t_end])
    interarrivals = np.diff(ta)                                 # exponential expected
    service = window_service(e.sim, e.t_warm, e.t_end)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    qq_erlang(interarrivals, k=1, title="Inter-arrivals", ax=ax[0])
    k_service = qq_erlang(service, title="Service times", ax=ax[1])
    plt.tight_layout()
    plt.savefig("qq_plots.png", dpi=200)
    plt.close(fig)

    # thinning reduces the correlation between consecutive samples
    fit = pd.DataFrame([chi2_erlang(interarrivals[::10], k=1), chi2_erlang(service[::20])],
                       index=["inter-arrival", "service"])
    print("\n2. chi-square fit\n", fit.round(3))

    #3. fleet-size sweep on the real model
    print("\n3. fleet-size sweep")
    kpis = ["availability rate", "availability phone", "availability stand",
            "lost walk", "lost renege", "mean wait", "taxi utilization"]
    df_n = sweep(Params(sim_time=SWEEP_TIME), [10, 15, 20, 30, 35, 40, 45, 50, 60], kpis)
    print(df_n[["n_taxis"] + kpis].round(3))
    errorbar_plot(df_n, "n_taxis", ["availability rate", "availability phone",
                                    "availability stand"], "availability", "sweep_availability.png")
    errorbar_plot(df_n, "n_taxis", ["mean wait"], "mean wait (min)", "sweep_wait.png")
    errorbar_plot(df_n, "n_taxis", ["taxi utilization"], "utilization", "sweep_utilization.png")

    # 4a Erlang B check: phone-only 
    print("\n4.a Erlang B validation")
    loss_cfg = dataclasses.replace(Params(sim_time=SWEEP_TIME), p_phone=1.0,
                                   rebalance_fraction=0.0, max_wait=0.0)
    df_b = sweep(loss_cfg, [15, 20, 30, 35, 40, 45, 50, 55, 60, 70, 80, 90], ["lost renege"])
    df_b["offered load a"] = LAM * df_b["ES"]                       # in Erlangs
    df_b["Erlang B"] = [erlang_b(n, a) for n, a in zip(df_b["n_taxis"], df_b["offered load a"])]
    print(df_b[["n_taxis", "offered load a", "ES", "lost renege", "lost renege hw",
                "lost renege lag1", "Erlang B"]].round(4))
    errorbar_plot(df_b, "n_taxis", ["lost renege"], "lost ratio",
                  "erlang_b_comparison.png", ref="Erlang B")


    #  4b. Erlang C check: phone-only 
    
    print("\n4.b Erlang C validation")
    wait_cfg = dataclasses.replace(Params(sim_time=SWEEP_TIME), p_phone=1.0,
                                   rebalance_fraction=0.0, max_wait=1e9)
    df_c = sweep(wait_cfg, [40, 42, 45, 50, 55, 60, 70, 80, 90], ["wait prob"])
    df_c["rho"] = LAM * df_c["ES"] / df_c["n_taxis"]
    df_c = df_c[df_c["rho"] < 0.95].copy()                  # near rho = 1 steady state is too slow
    df_c["Erlang C"] = [erlang_c(n, LAM * es) for n, es in zip(df_c["n_taxis"], df_c["ES"])]
    print(df_c[["n_taxis", "rho", "ES", "wait prob", "wait prob hw",
                "wait prob lag1", "Erlang C"]].round(4))
    plot_erlang_c(df_c)

    # 5. M/G/c check: phone-only, users wait indefinitely
    # compare the queue delay (arrival -> assignment): the pickup drive is not
    # part of the M/G/c waiting time
    print("\n5. M/G/c validation")
    wait_cfg = dataclasses.replace(Params(sim_time=SWEEP_TIME), p_phone=1.0,
                                   rebalance_fraction=0.0, max_wait=1e9)
    df_c = sweep(wait_cfg, [ 20, 30, 35, 40, 45, 50, 55, 60], ["mean queue wait"])
    df_c["rho"] = LAM * df_c["ES"] / df_c["n_taxis"]
    df_c = df_c[df_c["rho"] < 0.98].copy()                    # unstable queues are skipped
    df_c["M/G/c"] = [mgc_mean_wait(n, LAM, es, cv2) for n, es, cv2
                     in zip(df_c["n_taxis"], df_c["ES"], df_c["cv2 service"])]
    print(df_c[["n_taxis", "rho", "ES", "cv2 service", "mean queue wait",
                "mean queue wait hw", "M/G/c"]].round(4))
    if len(df_c):
        errorbar_plot(df_c, "n_taxis", ["mean queue wait"], "mean queueing delay (min)",
                      "mgc_comparison.png", ref="M/G/c")

# 6. plotting about rebalancing, change the number of taxi in case of changing the parameters
df_r = sweep_param(Params(sim_time=SWEEP_TIME, n_taxis=35), "rebalance_fraction",
                   [0.0, 0.05, 0.1, 0.2, 0.4],
                   ["availability rate", "availability stand", "mean wait"],
                   extra=["empty km ratio", "taxi utilization"])

plot_rebalancing(df_r)

#7. busy taxi over time
plot_busy_series(e)

# final run main

TARGET_AVAIL = 0.7         # required availability for phone users
TARGET_WAIT = 15.0          # max acceptable mean wait (min)
TAIL = 60.0

T_WARM =  e.t_warm         #  from 1
B_MIN = 1998.125                # pick from 1 the min batch
K = 30
N_TAXIS = 35              # from 3
N_STANDS = 10               # increase if "lost walk" dominates
MAX_WALK = 500             #  or relax the walking limit
CHECK_KPIS = ["availability rate", "availability phone", "mean wait", "taxi utilization"]
MAX_ITER = 4

if __name__ == "__main__":
    assert None not in (B_MIN, N_TAXIS), "fill in B_MIN and N_TAXIS first"
    t_warm = T_WARM if T_WARM is not None else 0.0
    FINAL = Params(n_taxis=N_TAXIS, n_stands=N_STANDS, max_walk=MAX_WALK,
                   sim_time=t_warm + K * B_MIN + TAIL, seed=12345)
    for _ in range(MAX_ITER):
        est = estimate(FINAL, n_batches=K, t_warm=T_WARM, tail=TAIL)
        t = est.table.loc[[k for k in CHECK_KPIS if k in est.table.index]]
        T_WARM = est.t_warm
        new_b = 2 * B_MIN if (t["lag1"].abs() > 0.2).any() else B_MIN
        new_w = 2 * T_WARM if (t["trend_p"] < 0.05).any() else T_WARM
        scale = max(1.0, float((t["rel_hw"] / 0.05).max()) ** 2)
        new_T = max(FINAL.sim_time * scale, new_w + K * new_b + TAIL)
        if new_b == B_MIN and new_w == T_WARM and new_T <= FINAL.sim_time:
            break
        B_MIN, T_WARM = new_b, new_w
        FINAL = dataclasses.replace(FINAL, sim_time=new_T)
        print(f"rerun: sim_time={new_T:.0f}, batch={B_MIN:.0f} min, t_warm={T_WARM:.0f} min")

    print(f"\n FINAL  n_taxis={N_TAXIS}  sim_time={FINAL.sim_time:.0f} min  "
          f"t_warm={T_WARM:.0f} min")
    print(est.table[["mean", "ci_low", "ci_high", "rel_hw", "lag1", "trend_p"]].round(4))

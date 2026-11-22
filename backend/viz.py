"""Server-side geometry helpers for the deck.gl frontend.

The backend owns the full simulation run; the browser pulls the map data one
simulated day at a time. These functions turn a completed
:class:`welfare_rs.Simulation` into:

* **timelines** — per-agent moving (trip) and stationary (activity) segments.
  Each route is simplified to a ~11 m tolerance and held as a float32 array, so
  an animated dot still tracks the real street geometry while the run stays
  bounded in memory (routes dominate it: they scale as agents x days x seeds).
* **a day store** — the saved form of those timelines: one file per
  (condition, seed) holding each day's playback payload (every trip and stay
  that touches that day, metro-wide) as compact, gzipped JSON. A day request is
  answered by sending one member's bytes as they are.
* **on-demand geometry / positions** — one trip's polyline, or every agent's
  position at an instant, read back from the day that holds it.

Locations are ``(lat, lon)``; deck.gl wants ``[lon, lat]`` so the payloads emit
that order. No web/visualization framework is imported here — these are plain
data transforms reused by the API layer.
"""

from __future__ import annotations

import bisect
import gzip
import json
import os
import pickle
import zipfile
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

LatLon = Tuple[float, float]
BBox = Tuple[float, float, float, float]  # (south, west, north, east)

DAY_MINUTES = 1440

# RGB colours shared with the frontend legend.
MODE_COLOR = {
    "car": [230, 80, 60],
    "walk": [80, 170, 90],
    "bike": [240, 180, 40],
    "transit": [70, 130, 220],
    "taxi": [150, 90, 200],
}
STATE_COLOR = {
    "home": [80, 170, 90],
    "work": [240, 150, 40],
    "leisure": [160, 90, 210],
    "in_transit": [230, 80, 60],
}

# Douglas-Peucker tolerance for stored routes, in degrees (~1e-4 deg ~ 11 m).
#
# Routes are simplified by METRIC TOLERANCE rather than to a fixed point count.
# That distinction is the whole point: a fixed count (this module used to send
# 12 evenly-spaced points) makes a dot visibly cut corners, because a 25 km
# commute becomes 11 straight hops. A tolerance keeps every corner and curve
# while collapsing a straight freeway run to its two endpoints, so the dot
# tracks the real road at any usable zoom — and the result is ~100x smaller
# than the raw polyline it replaces.
PATH_TOL_DEG = float(os.environ.get("WELFARE_RS_PATH_TOL_DEG", "1e-4"))

_EARTH_RADIUS_KM = 6371.0088


# ── Geometry math ─────────────────────────────────────────────────────────────

def _simplify_path(path: Sequence[LatLon]) -> np.ndarray:
    """Simplify a (lat, lon) polyline and return it as a float32 (N, 2) array.

    float32 gives ~1 m positional resolution at these latitudes — far finer
    than the simplification tolerance — at 8 bytes per point instead of the
    ~100 a Python tuple of floats costs.
    """
    if len(path) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if len(path) < 3:
        return np.asarray(path, dtype=np.float32).reshape(-1, 2)
    from shapely.geometry import LineString

    line = LineString([(lon, lat) for lat, lon in path])
    simple = line.simplify(PATH_TOL_DEG, preserve_topology=False)
    return np.array([(y, x) for x, y in simple.coords], dtype=np.float32)


def _cumulative_km(path) -> np.ndarray:
    """Cumulative great-circle distance (km) along a polyline, as float32."""
    p = np.asarray(path, dtype=np.float64).reshape(-1, 2)
    if len(p) < 2:
        return np.zeros(len(p), dtype=np.float32)
    lat1, lon1 = np.radians(p[:-1, 0]), np.radians(p[:-1, 1])
    lat2, lon2 = np.radians(p[1:, 0]), np.radians(p[1:, 1])
    h = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    seg = 2.0 * _EARTH_RADIUS_KM * np.arcsin(np.sqrt(h))
    out = np.zeros(len(p), dtype=np.float64)
    np.cumsum(seg, out=out[1:])
    return out.astype(np.float32)


# ── Timelines (per simulated day) ──────────────────────────────────────────────

def build_timelines(sim) -> Dict[int, dict]:
    """Per-agent timeline of moving (trip) and stationary (activity) segments
    for the simulation's *current* day.

    Reconstructs each agent's day from its realised trips: between trips the
    agent waits at the previous destination, with the state there being the
    purpose of the trip that brought it (home/work/leisure). ``path`` is the
    simplified route (float32 lat/lon) and ``cum`` its cumulative distances.
    """
    timelines: Dict[int, dict] = {}
    for agent in sim.agents:
        trips = sorted(agent.trips, key=lambda t: t.depart_time)
        moves: List[dict] = []
        stays: List[Tuple[int, int, LatLon, str]] = []
        prev_end = 0
        prev_loc: LatLon = agent.home
        prev_state = "home"
        for tr in trips:
            if tr.depart_time > prev_end:
                stays.append((prev_end, tr.depart_time, prev_loc, prev_state))
            # Drawn on the network the trip's mode used (walk/bike/drive).
            path = _simplify_path(sim.trip_geometry(agent, tr))
            moves.append(
                {
                    "t0": tr.depart_time,
                    "t1": tr.arrival_time,
                    "path": path,
                    "cum": _cumulative_km(path),
                    "mode": tr.mode,
                    "purpose": tr.purpose,
                }
            )
            prev_end = tr.arrival_time
            prev_loc = tr.destination
            prev_state = tr.purpose
        stays.append((prev_end, DAY_MINUTES, prev_loc, prev_state))
        timelines[agent.id] = {"moves": moves, "stays": stays}
    return timelines


def merge_day_timelines(per_day: Sequence[Dict[int, dict]]) -> Dict[int, dict]:
    """Concatenate per-day timelines into one multi-day timeline.

    Day ``d``'s times are shifted by ``d * 1440`` minutes so the days lay
    end-to-end, and every move is tagged with a stable ``trip_id``
    (``"<agent>-<day>-<index>"``) that names the trip when a dot is inspected.
    """
    merged: Dict[int, dict] = {}
    for day_index, tl_day in enumerate(per_day):
        off = day_index * DAY_MINUTES
        for aid, tl in tl_day.items():
            m = merged.setdefault(aid, {"moves": [], "stays": []})
            for i, mv in enumerate(tl["moves"]):
                m["moves"].append(
                    {
                        "trip_id": f"{aid}-{day_index}-{i}",
                        "t0": mv["t0"] + off,
                        "t1": mv["t1"] + off,
                        "path": mv["path"],
                        "cum": mv["cum"],
                        "mode": mv["mode"],
                        "purpose": mv["purpose"],
                    }
                )
            for (s0, s1, loc, state) in tl["stays"]:
                m["stays"].append((s0 + off, s1 + off, loc, state))
    return merged


def time_span(merged: Dict[int, dict]) -> int:
    """Largest timestamp across all moves/stays (minutes); 0 if empty."""
    hi = 0
    for tl in merged.values():
        for mv in tl["moves"]:
            hi = max(hi, mv["t1"])
        for (_s0, s1, _loc, _st) in tl["stays"]:
            hi = max(hi, s1)
    return hi


def _in_bbox(lat: float, lon: float, bbox: BBox) -> bool:
    south, west, north, east = bbox
    return south <= lat <= north and west <= lon <= east


# ── Day store (the saved map data, read back one day at a time) ─────────────────
#
# One zip per (condition, seed): ``meta.json`` plus one member per day window,
# each that day's playback payload as compact JSON, gzipped. The members are
# compressed already, so the zip itself is ZIP_STORED, and the server answers a
# day request by sending a member's bytes untouched (Content-Encoding: gzip) —
# no unpickling, no scanning the other 99 days, no re-encoding.
#
# This replaces a single pickle of the whole run, which every first view had to
# load in full: ~9 s and 1.45 GB for 2,000 agents x 100 days, and then ~2 s per
# request to scan every day for the one wanted.
#
# A payload holds parallel arrays rather than one object per trip, so the
# browser parses it fast and the colour is sent once per mode, not per trip:
#
#   trips:  agent, id, mode, purpose (indices into modes/purposes), and
#           offset (n+1 entries) slicing the flat point arrays path
#           ([lon, lat, lon, lat, ...], integers / path_scale) and time (one
#           timestamp per point, integers / time_scale).
#   stays:  agent, t0, t1, lon, lat (plain numbers), state (index into states).

STORE_VERSION = 1


def store_num_days(span: int) -> int:
    """Day windows a ``span``-minute timeline has: 0 .. span // 1440. When the
    run ends exactly at midnight the last window is that single instant — the
    playback clock can sit there before it wraps, so it has to exist."""
    return int(span) // DAY_MINUTES + 1


def day_window(day: int, span: int) -> Tuple[int, int]:
    """``(lo, hi)`` minutes of day ``day`` (both inclusive), clipped to the run."""
    lo = int(day) * DAY_MINUTES
    return lo, min(int(span), lo + DAY_MINUTES)


def _days_touching(a, b, n: int, span: int) -> range:
    """Day windows a segment ``[a, b]`` overlaps, inclusive at both ends.

    Inclusive because the map always fetched windows that way: a trip ending at
    exactly 24:00 is in both days, and a trip running past midnight (a few do)
    is in the next day too, so it never vanishes at the day change. A segment
    with ``a > b`` (an empty stay after such a trip) is tested the same way it
    always was.

    Closed form of "day d unless b < lo_d or a > hi_d": ``b >= lo_d`` is
    ``d <= b // 1440``, and ``a <= hi_d`` is ``d >= ceil(a / 1440) - 1`` — plus
    ``a <= span`` for the last window, whose end is clipped to the run.
    """
    if a > span:
        return range(0)
    first = max(0, int(-(-a // DAY_MINUTES)) - 1)
    last = min(n - 1, int(b // DAY_MINUTES))
    return range(first, last + 1)


def _py(x):
    """A numpy scalar as its Python value (json refuses numpy types)."""
    return x.item() if hasattr(x, "item") else x


# Trip points are sent as fixed-point integers: coordinates in units of 1e-5
# degree (~1 m) and timestamps in tenths of a minute — the precision the map
# has always been sent, with the client dividing back. Integers encode and parse
# far faster than floats, and are shorter on the wire.
PATH_SCALE = 100_000
TIME_SCALE = 10


def _fixed(values, ndigits: int) -> np.ndarray:
    """``round(v, ndigits) * 10**ndigits`` for every value, as int64.

    Exactly what ``round()`` gives, but vectorised (per-element ``round`` made
    saving a 100-day run take minutes). ``np.rint`` rounds half to even, as
    ``round`` does; the scaled product is exact for float32 input (the stored
    routes), and any value whose product lands within a hair of a .5 tie — where
    float64 product rounding could tip it — is redone with ``round`` itself.
    """
    src = np.asarray(values, dtype=np.float64).ravel()
    scale = 10.0 ** ndigits
    x = src * scale
    k = np.rint(x)
    for i in np.flatnonzero(np.abs(np.abs(x - np.floor(x)) - 0.5) < 1e-6):
        k[i] = round(round(float(src[i]), ndigits) * scale)
    return k.astype(np.int64)


def _trip_points(moves: List[dict]) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Every move's keyframes, fixed-point, in one vectorised pass.

    Returns ``(xy, time, bounds)``: move j's points are ``bounds[j]`` to
    ``bounds[j + 1]``, its coordinates ``xy[2 * bounds[j]:2 * bounds[j + 1]]``
    (``lon, lat, ...``). Each timestamp is ``t0 + (t1 - t0) * (cum / total)``
    in float64, the same arithmetic the map's keyframes always came from.
    """
    if not moves:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), [0]
    counts = np.array([len(mv["path"]) for mv in moves], dtype=np.int64)
    bounds = np.zeros(len(moves) + 1, dtype=np.int64)
    np.cumsum(counts, out=bounds[1:])
    path = np.concatenate([np.asarray(mv["path"], dtype=np.float32).reshape(-1, 2)
                           for mv in moves])
    cum = np.concatenate([np.asarray(mv["cum"], dtype=np.float32)
                          for mv in moves]).astype(np.float64)
    last = cum[bounds[1:] - 1]
    total = np.where(last != 0.0, last, 1.0)  # `float(cum[-1]) or 1.0`
    t0 = np.array([_py(mv["t0"]) for mv in moves], dtype=np.float64)
    t1 = np.array([_py(mv["t1"]) for mv in moves], dtype=np.float64)
    owner = np.repeat(np.arange(len(moves)), counts)
    times = t0[owner] + (t1 - t0)[owner] * (cum / total[owner])
    return _fixed(path[:, ::-1], 5), _fixed(times, 1), bounds.tolist()


def _stay_record(aid, s0, s1, loc, state) -> dict:
    lat, lon = loc
    return {
        "agent_id": int(aid),
        "t0": _py(s0),
        "t1": _py(s1),
        "lon": round(float(lon), 5),
        "lat": round(float(lat), 5),
        "state": state,
    }


def _vocab():
    """``(values, code)``: ``code(v)`` is v's index in ``values``, added on first use."""
    index: Dict[str, int] = {}

    def code(value: str) -> int:
        i = index.get(value)
        if i is None:
            i = index[value] = len(index)
        return i

    return index, code


def _pack_day(day: int, span: int, trips: List[int], metas: List[tuple], points,
              stays: List[dict], condition: str, seed: int) -> dict:
    """One day's payload (see the layout above). ``trips`` are indices into
    ``metas`` (agent, trip id, mode, purpose) and ``points`` (_trip_points)."""
    lo, hi = day_window(day, span)
    xy, tq, bounds = points
    modes, mode_code = _vocab()
    purposes, purpose_code = _vocab()
    states, state_code = _vocab()

    t_agent, t_id, t_mode, t_purpose, offset = [], [], [], [], [0]
    xy_parts, t_parts = [], []
    for j in trips:
        agent, trip_id, mode, purpose = metas[j]
        t_agent.append(agent)
        t_id.append(trip_id)
        t_mode.append(mode_code(mode))
        t_purpose.append(purpose_code(purpose))
        b0, b1 = bounds[j], bounds[j + 1]
        xy_parts.append(xy[2 * b0:2 * b1])
        t_parts.append(tq[b0:b1])
        offset.append(offset[-1] + (b1 - b0))
    path = np.concatenate(xy_parts).tolist() if xy_parts else []
    times = np.concatenate(t_parts).tolist() if t_parts else []

    s_agent, s_t0, s_t1, s_lon, s_lat, s_state = [], [], [], [], [], []
    for rec in stays:
        s_agent.append(rec["agent_id"])
        s_t0.append(rec["t0"])
        s_t1.append(rec["t1"])
        s_lon.append(rec["lon"])
        s_lat.append(rec["lat"])
        s_state.append(state_code(rec["state"]))

    return {
        "version": STORE_VERSION,
        "condition": condition,
        "seed": int(seed),
        "day": int(day),
        "t0": lo,
        "t1": hi,
        "path_scale": PATH_SCALE,
        "time_scale": TIME_SCALE,
        "modes": list(modes),
        "mode_colors": [MODE_COLOR.get(m, [200, 200, 200]) for m in modes],
        "purposes": list(purposes),
        "states": list(states),
        "state_colors": [STATE_COLOR.get(s, [150, 150, 150]) for s in states],
        "trips": {"agent": t_agent, "id": t_id, "mode": t_mode, "purpose": t_purpose,
                  "offset": offset, "path": path, "time": times},
        "stays": {"agent": s_agent, "t0": s_t0, "t1": s_t1,
                  "lon": s_lon, "lat": s_lat, "state": s_state},
    }


def _day_member(day: int) -> str:
    return f"day/{int(day):05d}.json.gz"


def write_day_store(path: str, merged: Dict[int, dict], span: int,
                    condition: str, seed: int) -> None:
    """Save a run's merged timeline as a day store at ``path`` (atomically).

    Within a day, trips and stays keep the timeline's order (agent by agent,
    then by time), the same order the map has always received them in.
    """
    span = int(span)
    n = store_num_days(span)
    trips: List[List[int]] = [[] for _ in range(n)]
    stays: List[List[dict]] = [[] for _ in range(n)]
    moves: List[dict] = []
    metas: List[tuple] = []
    for aid, tl in merged.items():
        for mv in tl["moves"]:
            if len(mv["path"]) == 0:
                continue  # nothing to draw (and no distance to place a dot by)
            days = _days_touching(_py(mv["t0"]), _py(mv["t1"]), n, span)
            if days:
                j = len(moves)
                moves.append(mv)
                metas.append((int(mv["trip_id"].split("-")[0]), mv["trip_id"],
                              mv["mode"], mv["purpose"]))
                for d in days:
                    trips[d].append(j)
        for (s0, s1, loc, state) in tl["stays"]:
            days = _days_touching(_py(s0), _py(s1), n, span)
            if days:
                rec = _stay_record(aid, s0, s1, loc, state)
                for d in days:
                    stays[d].append(rec)
    points = _trip_points(moves)
    del moves

    # Unique per process, so a migration and the server can never share a
    # temp file; os.replace makes whichever finishes last win, intact.
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr("meta.json", json.dumps({
                "version": STORE_VERSION, "condition": condition, "seed": int(seed),
                "time_span": span, "num_days": n,
            }))
            for d in range(n):
                body = json.dumps(_pack_day(d, span, trips[d], metas, points, stays[d],
                                            condition, seed),
                                  separators=(",", ":")).encode()
                # Level 4: within 5% of level 6's size at a third of the time.
                zf.writestr(_day_member(d), gzip.compress(body, compresslevel=4, mtime=0))
                trips[d] = stays[d] = []  # free each day once written
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def convert_legacy_store(pkl_path: str, path: str, condition: str, seed: int) -> None:
    """Write the day store for a run saved before day stores existed (its map
    data is one pickle of the whole merged timeline). The pickle is left alone."""
    with open(pkl_path, "rb") as fh:
        data = pickle.load(fh)
    merged = {int(k): v for k, v in data["merged"].items()}
    write_day_store(path, merged, int(data["time_span"]), condition, seed)


def read_day_gz(path: str, day: int) -> Optional[bytes]:
    """Day ``day``'s payload as stored (gzipped JSON), or None if out of range."""
    with zipfile.ZipFile(path) as zf:
        try:
            return zf.read(_day_member(day))
        except KeyError:
            return None


def read_day(path: str, day: int) -> Optional[dict]:
    """Day ``day``'s payload, decoded, or None if out of range."""
    gz = read_day_gz(path, day)
    return None if gz is None else json.loads(gzip.decompress(gz))


def trip_geometry(payload: dict, trip_id: str) -> Optional[dict]:
    """One trip's route + per-vertex timestamps from the day holding it, or None.

    The stored route is the simplified one the dots animate along, which is the
    route this endpoint has always returned.
    """
    tr = payload["trips"]
    try:
        i = tr["id"].index(trip_id)
    except ValueError:
        return None
    a, b = tr["offset"][i], tr["offset"][i + 1]
    flat, ps, ts = tr["path"], payload["path_scale"], payload["time_scale"]
    m = tr["mode"][i]
    return {
        "trip_id": trip_id,
        "agent_id": tr["agent"][i],
        "path": [[flat[2 * k] / ps, flat[2 * k + 1] / ps] for k in range(a, b)],
        "timestamps": [v / ts for v in tr["time"][a:b]],
        "mode": payload["modes"][m],
        "purpose": payload["purposes"][tr["purpose"][i]],
        "color": payload["mode_colors"][m],
    }


def positions_at(payload: dict, t: float, bbox: Optional[BBox] = None) -> List[dict]:
    """Every agent's marker at instant ``t`` (minutes) from the day holding t.
    In-transit agents are interpolated along their route; viewport-culled."""
    tr, st = payload["trips"], payload["stays"]
    flat, times, offset = tr["path"], tr["time"], tr["offset"]
    ps = payload["path_scale"]
    tq = t * payload["time_scale"]  # t in the stored integer time units
    found: Dict[int, Tuple[float, float, str, str]] = {}  # agent -> lat, lon, state, mode
    for i, aid in enumerate(tr["agent"]):
        a, b = offset[i], offset[i + 1]
        if aid in found or not (times[a] <= tq <= times[b - 1]):
            continue
        k = bisect.bisect_left(times, tq, a, b)  # first vertex at or after t
        if k == a:
            lon, lat = flat[2 * a], flat[2 * a + 1]
        else:
            f = (tq - times[k - 1]) / ((times[k] - times[k - 1]) or 1)
            lon = flat[2 * k - 2] + (flat[2 * k] - flat[2 * k - 2]) * f
            lat = flat[2 * k - 1] + (flat[2 * k + 1] - flat[2 * k - 1]) * f
        found[aid] = (lat / ps, lon / ps, "in_transit", payload["modes"][tr["mode"][i]])
    for i, aid in enumerate(st["agent"]):
        if aid not in found and st["t0"][i] <= t <= st["t1"][i]:
            found[aid] = (st["lat"][i], st["lon"][i], payload["states"][st["state"][i]], "")
    out: List[dict] = []
    for aid, (lat, lon, state, mode) in found.items():
        if bbox is not None and not _in_bbox(lat, lon, bbox):
            continue
        out.append({
            "agent_id": aid,
            "lon": round(lon, 5),
            "lat": round(lat, 5),
            "state": state,
            "mode": mode,
            "color": STATE_COLOR.get(state, [150, 150, 150]),
        })
    return out


# ── POIs ───────────────────────────────────────────────────────────────────

def pois_in_bbox(pois: Sequence[dict], bbox: Optional[BBox] = None, limit: int = 4000) -> List[dict]:
    """POIs inside the viewport bbox (all of them when bbox is None), capped to
    ``limit`` so dense areas stay responsive."""
    if bbox is None:
        return list(pois[:limit])
    out = []
    for p in pois:
        if _in_bbox(p["lat"], p["lon"], bbox):
            out.append(p)
            if len(out) >= limit:
                break
    return out

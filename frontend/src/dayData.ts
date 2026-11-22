// A loaded day of map data (GET /api/runs/{id}/day/{day}) and the per-frame
// queries the map makes of it. Pure functions, kept apart from the component so
// they can be exercised outside a browser.

import type { DayPayload, TripGeometry } from "./types";

/**
 * One loaded day: the payload, its trip points decoded from fixed-point into
 * typed arrays (degrees, minutes), and per agent its trips' and stays' indices.
 */
export interface DayData {
  payload: DayPayload;
  offset: Int32Array; // trip i's points are [offset[i], offset[i + 1])
  path: Float64Array; // flat [lon, lat, ...]
  time: Float64Array; // minutes, one per point
  byAgent: Map<number, { trips: number[]; stays: number[] }>;
}

export function indexDay(payload: DayPayload): DayData {
  const byAgent = new Map<number, { trips: number[]; stays: number[] }>();
  const slot = (agent: number) => {
    let s = byAgent.get(agent);
    if (!s) {
      s = { trips: [], stays: [] };
      byAgent.set(agent, s);
    }
    return s;
  };
  payload.trips.agent.forEach((agent, i) => slot(agent).trips.push(i));
  payload.stays.agent.forEach((agent, i) => slot(agent).stays.push(i));
  // Dividing an integer by the scale gives exactly the double that parsing the
  // decimal (e.g. "-73.98765") would, so positions match the old float payload.
  const tr = payload.trips;
  const path = new Float64Array(tr.path.length);
  for (let k = 0; k < path.length; k++) path[k] = tr.path[k] / payload.path_scale;
  const time = new Float64Array(tr.time.length);
  for (let k = 0; k < time.length; k++) time[k] = tr.time[k] / payload.time_scale;
  // The raw integer arrays are not needed again; drop them to halve the day's memory.
  tr.path = [];
  tr.time = [];
  return { payload, offset: Int32Array.from(tr.offset), path, time, byAgent };
}

/** Is trip i under way at minute t? */
export function tripActive(d: DayData, i: number, t: number): boolean {
  const a = d.offset[i];
  const b = d.offset[i + 1];
  return b > a && t >= d.time[a] && t <= d.time[b - 1];
}

// Piecewise-linear position along trip i at minute t -> [lon, lat].
export function tripPosition(d: DayData, i: number, t: number): [number, number] {
  const a = d.offset[i];
  const b = d.offset[i + 1];
  const ts = d.time;
  const xy = d.path;
  if (t <= ts[a]) return [xy[2 * a], xy[2 * a + 1]];
  if (t >= ts[b - 1]) return [xy[2 * (b - 1)], xy[2 * (b - 1) + 1]];
  let lo = a + 1;
  let hi = b - 1; // first vertex k with ts[k] >= t
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (ts[mid] >= t) hi = mid;
    else lo = mid + 1;
  }
  const k = lo;
  const f = (t - ts[k - 1]) / (ts[k] - ts[k - 1] || 1);
  return [
    xy[2 * k - 2] + (xy[2 * k] - xy[2 * k - 2]) * f,
    xy[2 * k - 1] + (xy[2 * k + 1] - xy[2 * k - 1]) * f,
  ];
}

/** Trip i's route as a TripsLayer datum, built from the day already in memory. */
export function tripGeometryOf(d: DayData, i: number): TripGeometry {
  const p = d.payload;
  const tr = p.trips;
  const a = d.offset[i];
  const b = d.offset[i + 1];
  const path: [number, number][] = [];
  for (let k = a; k < b; k++) path.push([d.path[2 * k], d.path[2 * k + 1]]);
  return {
    trip_id: tr.id[i],
    agent_id: tr.agent[i],
    path,
    timestamps: Array.from(d.time.subarray(a, b)),
    mode: p.modes[tr.mode[i]],
    purpose: p.purposes[tr.purpose[i]],
    color: p.mode_colors[tr.mode[i]],
  };
}

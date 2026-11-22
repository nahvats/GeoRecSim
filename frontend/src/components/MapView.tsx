import { useEffect, useRef, useState } from "react";
import maplibregl from "maplibre-gl";
import { MapboxOverlay } from "@deck.gl/mapbox";
import { ScatterplotLayer } from "@deck.gl/layers";
import { TripsLayer } from "@deck.gl/geo-layers";
import { getDay, getPois, getTripGeometry } from "../api";
import type { BBox, Poi, RGB, RunMeta, TripGeometry } from "../types";
import { indexDay, tripActive, tripGeometryOf, tripPosition, type DayData } from "../dayData";

const DAY = 1440;
const TRAIL = 60; // minutes of trail for the inspected trip

// Playback pace bounds, in real seconds per simulated day. The slider is
// linear in s/day (not in raw speed) so the slow end gets usable resolution.
const MIN_SEC_PER_DAY = 1;
const MAX_SEC_PER_DAY = 90;
const DEFAULT_SEC_PER_DAY = 30;

// Days held in memory: the one playing, the next (fetched ahead so midnight is
// seamless) and the one just left. A day is a few MB once parsed, so this caps
// the tab's map data at ~10-15 MB however long it plays; a day evicted here
// still comes back from the browser's HTTP cache (a 304, no download).
const MAX_CACHED_DAYS = 3;
// A day that failed to load is retried after this long, not every frame.
const RETRY_MS = 3000;

const IN_TRANSIT: RGB = [230, 80, 60];

const MAP_STYLE = "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json";

interface MapViewProps {
  run: RunMeta;
  seed: number;
  condition: string;
}

interface Marker {
  position: [number, number];
  color: RGB;
  agentId: number;
  trip?: number; // index into the day's trips, when in transit
  tripId?: string;
  dayKey: string;
  label: string;
}

function dayKeyOf(condition: string, seed: number, day: number): string {
  return `${condition}|${seed}|${day}`;
}

/** Time span for one (condition, seed), falling back to the study's full length. */
function spanOf(run: RunMeta, condition: string, seed: number): number {
  return run.time_spans?.[condition]?.[String(seed)] ?? run.num_days * DAY;
}

/** Last day window (the server stores 0 .. floor(span / 1440)). */
function lastDayOf(span: number): number {
  return Math.max(0, Math.floor(span / DAY));
}

function fmtClock(t: number): string {
  const day = Math.floor(t / DAY) + 1;
  const m = t % DAY;
  const hh = String(Math.floor(m / 60) % 24).padStart(2, "0");
  const mm = String(Math.floor(m) % 60).padStart(2, "0");
  return `Day ${day} · ${hh}:${mm}`;
}

function isAbort(err: unknown): boolean {
  return err instanceof DOMException && err.name === "AbortError";
}

export default function MapView({ run, seed, condition }: MapViewProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);
  const overlayRef = useRef<MapboxOverlay | null>(null);

  // Animation state lives in refs so the rAF loop never re-subscribes.
  const timeRef = useRef(0);
  const playingRef = useRef(true);
  const speedRef = useRef(DAY / DEFAULT_SEC_PER_DAY); // simulated minutes per real second
  const lastRef = useRef(performance.now());

  // Day cache (insertion order = recency) and the fetches in flight. The loop
  // asks for the day playing and, once that is in, the next one; anything else
  // in flight is aborted, so a fast scrub never piles up requests.
  const daysRef = useRef<Map<string, DayData>>(new Map());
  const inflightRef = useRef<Map<string, AbortController>>(new Map());
  const failedRef = useRef<Map<string, number>>(new Map()); // key -> when it failed
  const poisRef = useRef<Poi[]>([]);
  const poiAbortRef = useRef<AbortController | null>(null);
  const selectedTripRef = useRef<TripGeometry | null>(null);

  // Which (condition, seed) is being shown, and its time span. Held in refs so
  // the rAF loop (defined once per map init) always reads the live value, and a
  // separate effect can swap data without re-creating the map.
  const seedRef = useRef(seed);
  const conditionRef = useRef(condition);
  const shownRef = useRef(`${condition}|${seed}`); // last pair the swap effect acted on
  const timeSpanRef = useRef(spanOf(run, condition, seed));
  const syncRef = useRef<(() => void) | null>(null);
  const loadPoisRef = useRef<(() => void) | null>(null);

  const clockRef = useRef<HTMLSpanElement | null>(null);
  const scrubRef = useRef<HTMLInputElement | null>(null);
  const loadingShownRef = useRef(false);

  const [playing, setPlaying] = useState(true);
  const [secPerDay, setSecPerDay] = useState(DEFAULT_SEC_PER_DAY);
  const [loading, setLoading] = useState(false);
  const [inspected, setInspected] = useState<string | null>(null);

  const runId = run.run_id;
  const timeSpan = spanOf(run, condition, seed);

  function currentBBox(): BBox | undefined {
    const map = mapRef.current;
    if (!map) return undefined;
    const b = map.getBounds();
    return [b.getSouth(), b.getWest(), b.getNorth(), b.getEast()];
  }

  function dayIndexAt(t: number): number {
    return Math.min(Math.floor(t / DAY), lastDayOf(timeSpanRef.current));
  }

  function currentDayKey(): string {
    return dayKeyOf(conditionRef.current, seedRef.current, dayIndexAt(timeRef.current));
  }

  function markersAt(day: DayData | undefined, dayKey: string, t: number): Marker[] {
    const out: Marker[] = [];
    if (!day) return out;
    const p = day.payload;
    const tr = p.trips;
    const st = p.stays;
    for (const [agentId, idx] of day.byAgent) {
      let placed = false;
      for (const i of idx.trips) {
        if (tripActive(day, i, t)) {
          const mode = p.modes[tr.mode[i]];
          out.push({
            position: tripPosition(day, i, t),
            color: IN_TRANSIT,
            agentId,
            trip: i,
            tripId: tr.id[i],
            dayKey,
            label: `Agent ${agentId} · in transit${mode ? ` (${mode})` : ""}`,
          });
          placed = true;
          break;
        }
      }
      if (placed) continue;
      for (const j of idx.stays) {
        if (t >= st.t0[j] && t <= st.t1[j]) {
          out.push({
            position: [st.lon[j], st.lat[j]],
            color: p.state_colors[st.state[j]],
            agentId,
            dayKey,
            label: `Agent ${agentId} · ${p.states[st.state[j]]}`,
          });
          break;
        }
      }
    }
    return out;
  }

  function buildLayers(t: number) {
    const sel = selectedTripRef.current;
    const dayKey = currentDayKey();
    const layers: any[] = [
      new ScatterplotLayer({
        id: "pois",
        data: poisRef.current,
        getPosition: (d: Poi) => [d.lon, d.lat],
        getFillColor: [110, 110, 120],
        getRadius: 4,
        radiusMinPixels: 1,
        radiusMaxPixels: 2.5,
        opacity: 0.4,
        pickable: true,
        autoHighlight: true,
        highlightColor: [80, 140, 255, 200],
      }),
    ];
    if (sel) {
      layers.push(
        new TripsLayer({
          id: "inspected",
          data: [sel],
          getPath: (d: TripGeometry) => d.path,
          getTimestamps: (d: TripGeometry) => d.timestamps,
          getColor: (d: TripGeometry) => d.color,
          currentTime: t,
          trailLength: TRAIL,
          widthMinPixels: 4,
          capRounded: true,
          jointRounded: true,
          opacity: 0.9,
        })
      );
    }
    layers.push(
      new ScatterplotLayer({
        id: "agents",
        data: markersAt(daysRef.current.get(dayKey), dayKey, t),
        getPosition: (d: Marker) => d.position,
        getFillColor: (d: Marker) => d.color,
        getRadius: 14,
        radiusMinPixels: 3,
        radiusMaxPixels: 6,
        opacity: 0.95,
        pickable: true,
        autoHighlight: true,
        highlightColor: [255, 255, 255, 180],
        updateTriggers: { getPosition: t },
      })
    );
    return layers;
  }

  /** Drop every loaded day and abort every fetch (a seed/condition switch, unmount). */
  function resetDays() {
    for (const ctl of inflightRef.current.values()) ctl.abort();
    inflightRef.current.clear();
    daysRef.current.clear();
    failedRef.current.clear();
  }

  // ── Map init (once per run) ───────────────────────────────────────────────
  useEffect(() => {
    if (!containerRef.current) return;

    // Reset load state for this (re)mount so nothing from a prior mount (React
    // StrictMode / run change) leaks into this one.
    resetDays();
    seedRef.current = seed;
    conditionRef.current = condition;
    shownRef.current = `${condition}|${seed}`;
    timeSpanRef.current = spanOf(run, condition, seed);
    timeRef.current = 0;

    // Open framed on the principal city (where POIs and leisure live); the
    // full metro — suburban homes, commutes — is one zoom-out away.
    const core = run.core_bounds ?? run.bounds;
    const map = new maplibregl.Map({
      container: containerRef.current,
      style: MAP_STYLE,
      bounds: [
        [core.west, core.south],
        [core.east, core.north],
      ],
      fitBoundsOptions: { padding: 24 },
      attributionControl: false,
    });
    mapRef.current = map;
    const overlay = new MapboxOverlay({
      interleaved: false,
      layers: [],
      getTooltip: ({ object }: any) =>
        object && (object.label || object.category)
          ? {
              html: `<b>${object.label ?? object.category}</b>`,
              style: {
                background: "#1f2430",
                color: "#fff",
                fontSize: "12px",
                padding: "5px 9px",
                borderRadius: "6px",
              },
            }
          : null,
    });
    overlayRef.current = overlay;

    // Start fetching one day unless it is loaded, in flight, or failed recently.
    function request(day: number) {
      const cond = conditionRef.current;
      const sd = seedRef.current;
      const key = dayKeyOf(cond, sd, day);
      if (daysRef.current.has(key) || inflightRef.current.has(key)) return;
      const failedAt = failedRef.current.get(key);
      if (failedAt !== undefined && performance.now() - failedAt < RETRY_MS) return;
      const ctl = new AbortController();
      inflightRef.current.set(key, ctl);
      getDay(runId, day, sd, cond, ctl.signal)
        .then((payload) => {
          if (inflightRef.current.get(key) !== ctl) return; // reset while loading
          const days = daysRef.current;
          days.set(key, indexDay(payload));
          failedRef.current.delete(key);
          // Evict the least recently used, never the day playing.
          const keep = currentDayKey();
          for (const k of days.keys()) {
            if (days.size <= MAX_CACHED_DAYS) break;
            if (k !== keep && k !== key) days.delete(k);
          }
        })
        .catch((err) => {
          if (isAbort(err)) return;
          console.error(`loading day ${day + 1} failed`, err);
          if (inflightRef.current.get(key) === ctl) failedRef.current.set(key, performance.now());
        })
        .finally(() => {
          if (inflightRef.current.get(key) === ctl) inflightRef.current.delete(key);
        });
    }

    // Reconcile the day cache with the clock: the day playing first, then the
    // one after it (day 1 again at the end, since playback loops). Called every
    // frame; all of it is a few map lookups unless something has to start.
    function sync() {
      const day = dayIndexAt(timeRef.current);
      const last = lastDayOf(timeSpanRef.current);
      const next = day >= last ? 0 : day + 1;
      const cond = conditionRef.current;
      const sd = seedRef.current;
      const curKey = dayKeyOf(cond, sd, day);
      const nextKey = dayKeyOf(cond, sd, next);
      for (const [k, ctl] of inflightRef.current) {
        if (k !== curKey && k !== nextKey) {
          ctl.abort();
          inflightRef.current.delete(k);
        }
      }
      const days = daysRef.current;
      const cur = days.get(curKey);
      if (cur) {
        days.delete(curKey); // refresh recency
        days.set(curKey, cur);
        if (next !== day) request(next);
      } else {
        request(day);
      }
      const isLoading = !cur;
      if (isLoading !== loadingShownRef.current) {
        loadingShownRef.current = isLoading;
        setLoading(isLoading);
      }
    }
    syncRef.current = sync;

    // POIs depend on the seed and the viewport only — never on the day — so
    // they load on their own: at open, after a pan/zoom, on a seed switch.
    function loadPois() {
      poiAbortRef.current?.abort();
      const ctl = new AbortController();
      poiAbortRef.current = ctl;
      getPois(runId, currentBBox(), seedRef.current, ctl.signal)
        .then((pois) => {
          if (poiAbortRef.current === ctl) poisRef.current = pois;
        })
        .catch((err) => {
          if (!isAbort(err)) console.error("loading POIs failed", err);
        });
    }
    loadPoisRef.current = loadPois;

    let frame = 0;
    let lastClock = 0;
    const loop = (now: number) => {
      const dt = (now - lastRef.current) / 1000;
      lastRef.current = now;
      if (playingRef.current) {
        timeRef.current += speedRef.current * dt;
        if (timeRef.current > timeSpanRef.current) timeRef.current = 0;
      }
      const t = timeRef.current;
      sync();
      overlay.setProps({ layers: buildLayers(t) });
      if (scrubRef.current && document.activeElement !== scrubRef.current) {
        scrubRef.current.value = String(t);
      }
      // Update the clock via the DOM (not React state) so the toolbar doesn't
      // re-render ~10x/sec — that re-render was the speed-slider flicker.
      if (clockRef.current && now - lastClock > 100) {
        clockRef.current.textContent = fmtClock(t);
        lastClock = now;
      }
      frame = requestAnimationFrame(loop);
    };

    // The first day starts loading now, in parallel with the basemap, rather
    // than after the map's load event.
    sync();

    const onLoad = () => {
      map.addControl(overlay as unknown as maplibregl.IControl);
      loadPois();
      lastRef.current = performance.now();
      frame = requestAnimationFrame(loop);
    };
    map.on("load", onLoad);

    // Only the POIs are viewport-culled; the day's agents are metro-wide.
    let moveTimer: number | undefined;
    const onMoveEnd = () => {
      window.clearTimeout(moveTimer);
      moveTimer = window.setTimeout(loadPois, 250);
    };
    map.on("moveend", onMoveEnd);

    // Click an in-transit dot -> trace its route. The route is already in the
    // loaded day, so this needs no request (the endpoint is only a fallback).
    overlay.setProps({
      onClick: ({ object }: any) => {
        if (object && object.trip !== undefined) {
          const day = daysRef.current.get(object.dayKey);
          if (day) {
            const geom = tripGeometryOf(day, object.trip);
            selectedTripRef.current = geom;
            setInspected(geom.trip_id);
          } else {
            // The dot's day was evicted between frame and click (a click right
            // at a day change): ask the server instead.
            const pair = shownRef.current;
            void getTripGeometry(runId, object.tripId, seedRef.current, conditionRef.current)
              .then((geom) => {
                if (shownRef.current !== pair) return; // switched meanwhile
                selectedTripRef.current = geom;
                setInspected(geom.trip_id);
              })
              .catch((err) => console.error("loading trip route failed", err));
          }
        } else {
          selectedTripRef.current = null;
          setInspected(null);
        }
      },
    });

    return () => {
      cancelAnimationFrame(frame);
      window.clearTimeout(moveTimer);
      poiAbortRef.current?.abort();
      resetDays();
      map.remove();
      mapRef.current = null;
      overlayRef.current = null;
      syncRef.current = null;
      loadPoisRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [runId]);

  // ── Condition / seed switch (swap data only; the map itself stays put) ───────
  //
  // Deliberately NOT part of the map-init effect above, which is keyed on runId
  // alone: rebuilding the map here would refit the viewport and throw away the
  // user's pan/zoom every time they compared two recommenders.
  useEffect(() => {
    const pair = `${condition}|${seed}`;
    if (shownRef.current === pair) return; // initial render handled by map init
    const seedChanged = seedRef.current !== seed;
    shownRef.current = pair;
    seedRef.current = seed;
    conditionRef.current = condition;
    timeSpanRef.current = spanOf(run, condition, seed);
    // Free the old pair's days at once (dots clear immediately) and load the
    // new pair's day at the same clock time.
    resetDays();
    selectedTripRef.current = null;
    setInspected(null);
    if (timeRef.current > timeSpanRef.current) timeRef.current = 0;
    syncRef.current?.();
    if (seedChanged) loadPoisRef.current?.(); // POIs depend on the seed only
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [seed, condition]);

  // ── Controls ───────────────────────────────────────────────────────────────
  function togglePlay() {
    playingRef.current = !playingRef.current;
    setPlaying(playingRef.current);
  }
  function onScrub(e: React.ChangeEvent<HTMLInputElement>) {
    timeRef.current = parseFloat(e.target.value);
    playingRef.current = false;
    setPlaying(false);
  }
  function onSpeed(e: React.ChangeEvent<HTMLInputElement>) {
    // Slider value is inverted (right = faster): v -> (max+min) - v s/day.
    const v = parseFloat(e.target.value);
    const spd = MAX_SEC_PER_DAY + MIN_SEC_PER_DAY - v;
    speedRef.current = DAY / spd;
    setSecPerDay(spd);
  }
  function clearInspect() {
    selectedTripRef.current = null;
    setInspected(null);
  }

  return (
    <div className="map-wrap">
      <div ref={containerRef} className="map" />
      <div className="map-ctl">
        <button onClick={togglePlay}>{playing ? "⏸ Pause" : "▶ Play"}</button>
        <span className="clock" ref={clockRef}>Day 1 · 00:00</span>
        <input
          ref={scrubRef}
          type="range"
          min={0}
          max={timeSpan}
          step={1}
          defaultValue={0}
          onChange={onScrub}
          className="scrub"
        />
        <span className="speed-label">⏩ {secPerDay}s/day</span>
        <input
          type="range"
          min={MIN_SEC_PER_DAY}
          max={MAX_SEC_PER_DAY}
          step={1}
          value={MAX_SEC_PER_DAY + MIN_SEC_PER_DAY - secPerDay}
          onChange={onSpeed}
          className="speed"
        />
        {loading && <span className="loading-dot" title="loading this day's trips" />}
      </div>
      {inspected && (
        <div className="inspect-chip" onClick={clearInspect}>
          inspecting trip {inspected} · click to clear
        </div>
      )}
    </div>
  );
}

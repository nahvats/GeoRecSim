// Shared API types (mirror backend/models.py and backend/viz.py outputs).

/** One recommender the user built. Every field is a knob on the same scorer. */
export interface RecommenderSpec {
  label: string;
  w_rating: number;
  w_relevance: number;
  w_proximity: number;
  w_popularity: number;
  /** lambda of Eq. 11: the share of the score that is personalization, in [0, 1]. */
  personalization_lambda: number;
  distance_scale_km: number;
  popularity_gamma: number;
  prior_strength: number;
  exploration: number;
  /** "" | "pup" | "rm" | "pup_rm" */
  welfare_gate: string;
  pup_alpha: number;
  rm_epsilon: number;
  random_ranking: boolean;
}

/** The base-score components, in the order they are shown to the user. They
 * renormalize among themselves; personalization is weighted by lambda outside them. */
export const WEIGHT_KEYS = [
  "w_rating",
  "w_relevance",
  "w_proximity",
  "w_popularity",
] as const;
export type WeightKey = (typeof WEIGHT_KEYS)[number];

export interface RunConfig {
  city: string;
  num_agents: number;
  num_days: number;
  // Base seed for the sweep (seed .. seed + num_seeds - 1). Omitted by the UI
  // so the backend draws a fresh one per run; send it only to replay a study.
  seed?: number;
  num_seeds: number;
  // Recommenders to run. The No-RS and Oracle controls are always added
  // server-side, so an empty array is a valid "controls only" study.
  recommenders: RecommenderSpec[];
  use_real_pois: boolean;
}

/** A preset is a set of values for the same knobs, not a different design. */
export interface Preset extends Partial<RecommenderSpec> {
  name: string;
}

// Paper Table 1 (aggregate welfare) — one row per condition, averaged over seeds.
export interface Table1Row {
  condition: string;
  mean_utility: number; // Ū
  sigma_u: number; // std of per-seed Ū
  neg_rate: number; // fraction of leisure trips with U < 0
  abstention_rate: number; // fraction of opportunities the RS withheld
  gini: number;
  n_leisure_trips: number;
}

// Paper Table 2 (over-recommendation cost), treatment vs matched No-RS.
export interface Table2Row {
  condition: string;
  harmed_pct: number;
  improved_pct: number;
  mean_orc: number | null;  // null when no pair was harmed
  n_matched: number;
}

export interface Headline {
  mean_utility: number;
  sigma_u: number;
  neg_rate: number;
  harmed_pct: number | null;
  improved_pct: number | null;
  mean_orc: number | null;
}

export interface City {
  key: string;
  label: string;
}

export interface CitiesResponse {
  cities: City[];
  presets: Preset[]; // starting points for the recommender builder
  control: string; // the pinned No-RS control's label
  oracle: string; // the pinned Oracle (upper-bound) control's label
  max_recommenders: number;
  treatments: string[]; // deprecated fixed vocabulary
  pois_available: Record<string, boolean>; // per city key
  warmed?: Record<string, boolean>; // road network cached on disk
  precomputed?: Record<string, boolean>; // routing matrices precomputed
  defaults: RunConfig;
}

// ── Dashboard metrics ────────────────────────────────────────────────────────

export interface SegmentCell {
  n: number;
  mean_utility: number;
  neg_rate: number;
}

export interface SpatialCell {
  n: number;
  mean_distance_km: number;
  mean_emissions_g: number;
  mean_travel_min: number;
  median_detour: number;
  median_excess_km: number;
}

/** One simulated day, averaged across seeds. Indexable, because the chart
 *  frame builder pulls a metric out by name. */
export interface DayRecord {
  [metric: string]: number;
  day: number;
  leisure_trips: number;
  acceptance_rate: number;
  mean_utility: number;
  gini: number;
  top1_share: number;
  top5_share: number;
  top10_share: number;
  coverage: number;
  total_visits: number;
  n_places: number;
  all_rate: number;
  recommended_rate: number;
  organic_rate: number;
  all_n: number;
  recommended_n: number;
  organic_n: number;
}

export interface ConditionMetrics {
  per_day: DayRecord[];
  segments: Record<string, Record<string, SegmentCell>>; // income | trust | paradigm
  category_by_income: Record<string, Record<string, number>>;
  spatial: { overall: SpatialCell; by_income: Record<string, SpatialCell> };
  lorenz: [number, number][];
  footfall: Record<string, number>;
  taste: Record<string, number>;
}

/** One agent's home, carrying each arm's utility delta vs the control. */
export interface WelfareMapRow {
  lat: number;
  lon: number;
  income: string;
  delta: Record<string, number>;
}

export interface RunMeta {
  run_id: string;
  config: RunConfig;
  seeds: number[];
  default_seed: number;
  conditions: string[]; // "No RS" first, then the recommenders that ran
  default_condition: string; // first recommender, else "No RS"
  // {condition: {seed: time span}} — the scrubber's extent depends on both.
  time_spans: Record<string, Record<string, number>>;
  table1: Table1Row[]; // one row per condition
  table2: Table2Row[]; // one row per recommender (the control has none)
  headlines: Record<string, Headline>; // per condition
  aggregate: Record<string, Record<string, number>>; // per condition
  metrics: Record<string, ConditionMetrics>; // dashboard panels, per condition
  welfare_map: WelfareMapRow[]; // agent homes + per-condition utility delta
  income_bands: string[]; // poorest-first, for stable chart axes
  trust_groups: string[]; // Q1..Q4
  view: { latitude: number; longitude: number };
  bounds: { south: number; west: number; north: number; east: number }; // full metro
  core_bounds: { south: number; west: number; north: number; east: number }; // principal city
  num_days: number;
  num_intersections: number;
  poi_count: number;
  poi_source: string;
  city_label: string;
  created_at: number | null; // epoch seconds, when the study was submitted
  duration_sec: number | null; // wall-clock time the study took
}

/** One row of GET /api/runs — enough to list and open a run, no geometry. */
export interface RunSummary {
  run_id: string;
  status: "running" | "done" | "error" | "cancelled";
  /** False when a finished run's results have been evicted from memory. */
  available: boolean;
  city: string | null;
  city_label: string | null;
  conditions: string[];
  num_agents: number | null;
  num_days: number | null;
  num_seeds: number | null;
  created_at: number | null; // epoch seconds
  finished_at: number | null;
  error: string | null;
  progress: RunProgress;
  /** True when the study was reopened from storage rather than simulated. */
  reopened?: boolean;
}

/** One row of GET /api/stored: a study saved on disk (the Storage tab). */
export interface StoredStudy {
  run_id: string;
  city: string;
  city_label: string;
  saved_at: number; // epoch seconds
  num_agents: number;
  num_days: number;
  num_seeds: number;
  conditions: string[];
  /** Each built arm's settings as it ran. */
  recommenders: (RecommenderSpec & { oracle?: boolean })[];
  table1: { condition: string; mean_utility: number; sigma_u: number; abstention_rate: number | null }[];
  /** False when its checkpoints are incomplete; `reason` says why. */
  reopenable: boolean;
  reason: string | null;
  /** Currently loaded on the server. */
  open: boolean;
}

export interface CreateRunResponse {
  run_id: string;
  status: "ready" | "running";
  meta?: RunMeta;
}

export type RGB = [number, number, number];

/**
 * One simulated day of map data: every trip and stay touching the day, metro-wide
 * (GET /api/runs/{id}/day/{day}). Parallel arrays, not one object per trip; the
 * layout is documented with viz.write_day_store on the backend.
 */
export interface DayPayload {
  version: number;
  condition: string; // which condition the server actually resolved to
  seed: number;
  day: number;
  t0: number;
  t1: number;
  path_scale: number; // trips.path holds integers: degrees * path_scale
  time_scale: number; // trips.time holds integers: minutes * time_scale
  modes: string[];
  mode_colors: RGB[]; // parallel to modes
  purposes: string[];
  states: string[];
  state_colors: RGB[]; // parallel to states
  trips: {
    agent: number[];
    id: string[];
    mode: number[]; // index into modes
    purpose: number[]; // index into purposes
    offset: number[]; // trip i's points are [offset[i], offset[i + 1])
    path: number[]; // flat [lon, lat, lon, lat, ...] / path_scale, one pair per point
    time: number[]; // one timestamp per point, minutes / time_scale
  };
  stays: {
    agent: number[];
    t0: number[];
    t1: number[];
    lon: number[];
    lat: number[];
    state: number[]; // index into states
  };
}

export interface TripGeometry {
  trip_id: string;
  agent_id: number;
  path: [number, number][];
  timestamps: number[];
  mode: string;
  purpose: string;
  color: RGB;
}

export interface Poi {
  lon: number;
  lat: number;
  category: string;
  label: string;
}

export type BBox = [number, number, number, number]; // south, west, north, east

/**
 * Study progress, counted in simulated days. `current`/`total` cover the whole
 * (seed x condition) grid; `per_condition` breaks it down per arm — all of them
 * run at once, so a single figure would hide that.
 */
export interface RunProgress {
  current: number;
  total: number;
  cond_total?: number; // per-arm denominator (seeds x days)
  per_condition?: Record<string, number>; // condition -> sim-days done
  /** Seconds since the study was submitted, measured on the SERVER. */
  elapsed_sec?: number;
  /** Client-side only: Date.now() when elapsed_sec was received, so the UI can
   *  advance the timer between ticks without trusting the browser clock to
   *  agree with the server's. */
  observed_at?: number;
}

export type ProgressEvent =
  | ({ type: "progress" } & RunProgress)
  | { type: "done"; run_id: string }
  | { type: "error"; message: string }
  | { type: "cancelled"; run_id: string };

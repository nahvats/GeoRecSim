"""Recommender-system module for leisure activity recommendations.

This file implements:
- A Google Maps replica recommender based on Prominence, Relevance, Proximity.
- Popularity-based recommenders for OpenTable, Spotify/Ticketmaster, and ClassPass.

The module is intentionally independent from the ABM notebook so it can be plugged
into agent decision logic later.
"""

from __future__ import annotations

import hashlib
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .utils import haversine_km


Coordinate = Tuple[float, float]


LEISURE_SUBTYPE_TO_CATEGORIES: Dict[str, Tuple[str, ...]] = {
    "food_takeout": ("food_takeout", "restaurant", "food"),
    "food_dine_in": ("restaurant", "food"),
    "live_music": ("live_music", "concert_venue", "music_event"),
    "workout_or_run": ("fitness_studio", "gym", "running_route"),
    "cafe_friend": ("cafe",),
    "museum": ("museum",),
    "park": ("park",),
}


LEISURE_SUBTYPE_TO_DEFAULT_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "food_takeout": ("takeout", "quick", "food"),
    "food_dine_in": ("restaurant", "dinner", "food"),
    "live_music": ("live", "concert", "music"),
    "workout_or_run": ("workout", "fitness", "run"),
    "cafe_friend": ("cafe", "coffee", "friends"),
    "museum": ("museum", "art", "culture"),
    "park": ("park", "green", "outdoor"),
}


@dataclass(frozen=True)
class Place:
    """A candidate place or event that can be recommended."""

    place_id: str
    name: str
    category: str
    location: Coordinate
    # Category tokens, shared by every POI of the same category. These feed the
    # *relevance* term, which Jaccards them against the subtype's generic query
    # tokens — so relevance measures category fit and is near-constant within a
    # subtype. It carries no agent-specific information, by design.
    keywords: Tuple[str, ...] = field(default_factory=tuple)
    # Taste tags recovered from the business name (welfare_rs.tastes): "pizza",
    # "yoga", "jazz". Deliberately NOT in ``keywords``: relevance compares
    # keywords against tokens that are *identical* to the category keywords, so
    # a restaurant scores a perfect 1.0 today and appending "thai" would grow
    # the union without growing the intersection — a 25% relevance penalty for
    # being well-labelled. These drive the agent's own utility and the
    # personalization the platform learns, never relevance.
    taste_tags: Tuple[str, ...] = field(default_factory=tuple)
    rating: float = 0.0
    review_count: int = 0
    popularity: float = 0.0


@dataclass(frozen=True)
class UserContext:
    """User context passed into recommenders."""

    user_id: int
    location: Coordinate
    query_keywords: Tuple[str, ...] = field(default_factory=tuple)
    interest_keywords: Tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Recommendation:
    """Scored recommendation with score breakdown for transparency."""

    source: str
    place: Place
    score: float
    components: Dict[str, float]


class PlaceDynamics:
    """Live rating / review / popularity state for the place catalog.

    Static ``Place`` records hold each POI's *base* prominence (the synthetic
    prior). This store accumulates what happens during the simulation — visits
    (footfall) and like/dislike feedback from agents who accepted a
    recommendation — and exposes the *effective* signals the recommenders score
    with:

    * ``rating``       — Bayesian average: the base rating acts as a prior with
      pseudo-weight ``prior_weight``; each like counts as a ``like_star`` review
      and each dislike as a ``dislike_star`` review.
    * ``review_count`` — base count plus one review per recorded feedback.
    * ``popularity``   — pure footfall: the number of recorded visits
      (recommended *and* organic), plus the flat ``popularity_prior_visits``
      smoothing constant. The synthetic base popularity is deliberately NOT
      carried in — it exists only as a cold-start stand-in for recommenders
      that run without a PlaceDynamics.

    Deterministic (pure counters, no RNG); shared by every recommender in the
    stack so a like on one platform raises the POI's public prominence on all.

    The same signals are part of the agents' activity benefit
    (``Simulation.activity_benefit``: ``quality`` and the footfall share), so
    agents and recommenders must read the same numbers. :meth:`publish`
    freezes the counters as they stand; from then on ``rating``,
    ``review_count`` and ``popularity`` report the published state, while
    visits and feedback keep accumulating in the live counters. The
    simulation publishes at the start of every day, before anyone plans, so a
    venue is worth the same when an agent plans its evening, when a platform
    ranks it and when the trip is credited. Until the first ``publish`` the
    live counters are read directly.
    """

    def __init__(self, catalog: Sequence[Place], config: Optional[Dict[str, float]] = None):
        from . import params

        cfg = dict(params.POI_DYNAMICS)
        if config:
            cfg.update(config)
        self.prior_weight = float(cfg["prior_weight"])
        self.like_star = float(cfg["like_star"])
        self.dislike_star = float(cfg["dislike_star"])
        self.rating_min = float(cfg["rating_min"])
        self.rating_max = float(cfg["rating_max"])
        self.popularity_prior_visits = float(cfg["popularity_prior_visits"])

        self._base: Dict[str, Tuple[float, int, float]] = {
            p.place_id: (p.rating, p.review_count, p.popularity) for p in catalog
        }
        self.visits: Dict[str, int] = {}
        self.likes: Dict[str, int] = {}
        self.dislikes: Dict[str, int] = {}
        # (visits, likes, dislikes) as last published, or None before the
        # first publish (the live counters are then read directly).
        self._published: Optional[Tuple[Dict[str, int], Dict[str, int], Dict[str, int]]] = None
        from . import params as _params

        self._quality_lo, self._quality_hi = (
            float(v) for v in _params.CATALOG_PARAMS["rating_range"])

    def publish(self) -> None:
        """Freeze the counters: the state everyone reads until the next call."""
        self._published = (dict(self.visits), dict(self.likes), dict(self.dislikes))

    def _counters(self) -> Tuple[Dict[str, int], Dict[str, int], Dict[str, int]]:
        if self._published is not None:
            return self._published
        return self.visits, self.likes, self.dislikes

    def record_visit(self, place_id: str) -> None:
        if place_id:
            self.visits[place_id] = self.visits.get(place_id, 0) + 1

    def record_feedback(self, place_id: str, liked: bool) -> None:
        if not place_id:
            return
        if liked:
            self.likes[place_id] = self.likes.get(place_id, 0) + 1
        else:
            self.dislikes[place_id] = self.dislikes.get(place_id, 0) + 1

    def rating(self, place: Place) -> float:
        base_rating = self._base.get(place.place_id, (place.rating, 0, 0.0))[0]
        _visits, all_likes, all_dislikes = self._counters()
        likes = all_likes.get(place.place_id, 0)
        dislikes = all_dislikes.get(place.place_id, 0)
        if likes == 0 and dislikes == 0:
            return base_rating
        blended = (
            base_rating * self.prior_weight + self.like_star * likes + self.dislike_star * dislikes
        ) / (self.prior_weight + likes + dislikes)
        return max(self.rating_min, min(self.rating_max, blended))

    def review_count(self, place: Place) -> int:
        base = self._base.get(place.place_id, (0.0, place.review_count, 0.0))[1]
        _visits, likes, dislikes = self._counters()
        return base + likes.get(place.place_id, 0) + dislikes.get(place.place_id, 0)

    def popularity(self, place: Place) -> float:
        return self.popularity_prior_visits + self._counters()[0].get(place.place_id, 0)

    def quality(self, place: Place) -> float:
        """The venue's rating on the activity benefit's quality scale: the
        catalog's rating range mapped to 0-1 (params.ACTIVITY_BENEFIT). Linear
        in stars and not clipped."""
        return (self.rating(place) - self._quality_lo) / (self._quality_hi - self._quality_lo)

    def popularity_shares(self, places: Sequence[Place]) -> Optional[List[float]]:
        """Each place's footfall relative to the busiest of ``places``, in
        [0, 1], or None when none of them has any footfall yet."""
        raw = [max(0.0, self.popularity(p)) for p in places]
        peak = max(raw) if raw else 0.0
        if peak <= 0.0:
            return None
        return [r / peak for r in raw]

    def snapshot(self, place_id: str) -> Dict[str, float]:
        """Current dynamic state for one place (diagnostics)."""
        return {
            "visits": self.visits.get(place_id, 0),
            "likes": self.likes.get(place_id, 0),
            "dislikes": self.dislikes.get(place_id, 0),
        }


def venue_quality(rating: float) -> float:
    """A star rating on the activity benefit's quality scale: the catalog's
    rating range mapped to 0-1, linear and not clipped (params.ACTIVITY_BENEFIT)."""
    from . import params

    lo, hi = params.CATALOG_PARAMS["rating_range"]
    return (float(rating) - lo) / (hi - lo)


def _normalize(values: Sequence[float]) -> List[float]:
    """Min-max normalize a sequence; return 1.0 for all if constant."""
    if not values:
        return []
    vmin = min(values)
    vmax = max(values)
    if math.isclose(vmin, vmax):
        return [1.0 for _ in values]
    return [(v - vmin) / (vmax - vmin) for v in values]


def _normalize_tokens(tokens: Iterable[str]) -> frozenset:
    """Lower/strip tokens into a set (the form Jaccard compares)."""
    return frozenset(t.lower().strip() for t in tokens if t)


def _jaccard(set_a: frozenset, set_b: frozenset) -> float:
    """Jaccard similarity of two already-normalized token sets, in [0, 1]."""
    if not set_a or not set_b:
        return 0.0
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    return inter / max(1, union)


def _token_overlap_score(tokens_a: Iterable[str], tokens_b: Iterable[str]) -> float:
    """Return overlap score in [0, 1] using Jaccard similarity.

    Thin wrapper kept for callers that pass raw token iterables; the hot path
    (GoogleMapsReplica) precomputes the sets once and calls ``_jaccard`` directly.
    """
    return _jaccard(_normalize_tokens(tokens_a), _normalize_tokens(tokens_b))


class RecommenderSystem(ABC):
    """Base interface for recommenders."""

    def __init__(
        self,
        name: str,
        catalog: Sequence[Place],
        dynamics: Optional[PlaceDynamics] = None,
        prior_strength: Optional[float] = None,
        exploration: Optional[float] = None,
    ):
        from . import params, tastes

        fp = params.FEEDBACK_PARAMS
        tp = params.TASTE_PARAMS
        self.name = name
        self.catalog = list(catalog)
        self.place_by_id = {p.place_id: p for p in self.catalog}
        # Shared live rating/review/popularity state; None falls back to the
        # static values baked into each Place.
        self.dynamics = dynamics
        # The user model (see _personalization_parts): per user, how often each
        # place and each taste tag was shown and liked. Read from
        # FEEDBACK_PARAMS rather than hardcoded, so a builder-defined
        # recommender can set the two knobs that matter.
        self.prior_strength = max(
            1e-6, fp["rs_prior_strength"] if prior_strength is None else float(prior_strength)
        )
        self.prior_like_rate = float(fp["rs_prior_like_rate"])
        self.exploration = max(
            0.0, fp["rs_exploration"] if exploration is None else float(exploration)
        )
        self.place_weight = float(fp["rs_place_weight"])
        self.user_place_counts: Dict[int, Dict[str, List[float]]] = {}
        self.user_tag_counts: Dict[int, Dict[str, List[float]]] = {}
        # Feedback on a tag also counts, partly, for similar tags in its family
        # (tastes.TASTE_SIMILARITY): tag -> ((tag, similarity), ...), itself
        # included. Venue-side knowledge, like a catalog's category tree: it
        # says which kinds of venue resemble each other, nothing about the user.
        close, related = tp["similarity_close"], tp["similarity_related"]
        self._tag_neighbours: Dict[str, Tuple[Tuple[str, float], ...]] = {}
        for vocab in tastes.TASTE_VOCAB.values():
            for tag in vocab:
                self._tag_neighbours[tag] = tuple(
                    (other, s) for other in vocab
                    if (s := tastes.kind_similarity(tag, other, close, related)) > 0.0
                )

    # Effective prominence signals (dynamic when a PlaceDynamics is wired).

    def _rating(self, place: Place) -> float:
        return self.dynamics.rating(place) if self.dynamics is not None else place.rating

    def _review_count(self, place: Place) -> int:
        return self.dynamics.review_count(place) if self.dynamics is not None else place.review_count

    def _popularity(self, place: Place) -> float:
        return self.dynamics.popularity(place) if self.dynamics is not None else place.popularity

    @abstractmethod
    def recommend(
        self,
        user: UserContext,
        leisure_subtype: str,
        top_k: int = 5,
    ) -> List[Recommendation]:
        """Return ranked recommendations for a leisure subtype."""

    def _filter_by_subtype(self, leisure_subtype: str) -> List[Place]:
        allowed = LEISURE_SUBTYPE_TO_CATEGORIES.get(leisure_subtype, ())
        if not allowed:
            return []
        return [p for p in self.catalog if p.category in allowed]

    def _like_rate(self, counts: Optional[List[float]]) -> float:
        """Estimated chance this user likes it: the like share, pulled toward
        the prior like rate by ``prior_strength`` pseudo-observations, so a
        single like or dislike does not read as certainty."""
        m, p0 = self.prior_strength, self.prior_like_rate
        if not counts:
            return p0
        shown, liked = counts
        return (liked + m * p0) / (shown + m)

    def _personalization_parts(self, user_id: int, place: Place) -> Tuple[float, float]:
        """``(estimate, ranking score)`` of how much this user will like
        ``place``, both in [0, 1] and 0.5-centred before any feedback.

        Uğurel & Yabe (2026) Eq. 12's structure, ``Ω · place + (1 − Ω) · mean
        over the place's tags``, with each affinity being the estimated like
        rate (:meth:`_like_rate`) of this exact place or of that kind of place.
        The tag part is what generalises: having liked two Thai restaurants,
        the platform favours a third it has never sent anyone to.

        The ranking score adds an exploration bonus to each tag,
        ``exploration / sqrt(times shown + 1)`` (upper-confidence-bound style):
        large for kinds of place this user has rarely been shown, shrinking as
        evidence builds. Without it the ranking keeps showing the one kind of
        venue that first came out on top and never learns about the others.
        The estimate is the same quantity without the bonus, for whoever needs
        a belief rather than a ranking (the welfare layer's V̂).
        """
        place_rate = self._like_rate(self.user_place_counts.get(user_id, {}).get(place.place_id))
        if place.taste_tags:
            tag_counts = self.user_tag_counts.get(user_id, {})
            rates, bonuses = [], []
            for tag in place.taste_tags:
                counts = tag_counts.get(tag)
                rates.append(self._like_rate(counts))
                bonuses.append(self.exploration / math.sqrt((counts[0] if counts else 0.0) + 1.0))
            tag_rate = sum(rates) / len(rates)
            tag_bonus = sum(bonuses) / len(bonuses)
        else:
            tag_rate, tag_bonus = self.prior_like_rate, 0.0
        omega = self.place_weight
        estimate = omega * place_rate + (1.0 - omega) * tag_rate
        ranking = min(1.0, estimate + (1.0 - omega) * tag_bonus)
        return estimate, ranking

    def _personalization_score(self, user_id: int, place: Place) -> float:
        """Personalization component of the ranking, in [0, 1]."""
        return self._personalization_parts(user_id, place)[1]

    def record_feedback(
        self,
        user_id: int,
        place_id: str,
        liked: bool,
        feedback_strength: float = 1.0,
    ) -> None:
        """Count one like or dislike for this place and its kinds of place.

        Every feedback event counts once. ``feedback_strength`` is accepted for
        the orchestrator interface and ignored: it sat at its floor for over 80%
        of events, so it carried almost no information. The place's tags each
        get a full observation, and every similar tag a fraction of one equal to
        its similarity (the strongest, if the place has several tags).
        """
        del feedback_strength
        place = self.place_by_id.get(place_id)
        if place is None:
            return
        like = 1.0 if liked else 0.0

        counts = self.user_place_counts.setdefault(user_id, {}).setdefault(place_id, [0.0, 0.0])
        counts[0] += 1.0
        counts[1] += like

        weights: Dict[str, float] = {}
        for tag in place.taste_tags:
            for other, s in self._tag_neighbours.get(tag, ((tag, 1.0),)):
                if s > weights.get(other, 0.0):
                    weights[other] = s
        tag_counts = self.user_tag_counts.setdefault(user_id, {})
        for tag, w in weights.items():
            c = tag_counts.setdefault(tag, [0.0, 0.0])
            c[0] += w
            c[1] += w * like


class GoogleMapsReplica(RecommenderSystem):
    """Google Maps-like ranking with Prominence, Relevance, and Proximity.

    Prominence:
      Uses rating and review count.
    Relevance:
      Keyword overlap between place keywords and user query/interests.
    Proximity:
      Exponential decay with distance from user location.
    """

    def __init__(
        self,
        catalog: Sequence[Place],
        prominence_weight: float = 0.45,
        relevance_weight: float = 0.35,
        proximity_weight: float = 0.20,
        personalization_weight: float = 0.10,
        distance_scale_km: float = 5.0,
        coord_scale_km: float = 1.0,
        coord_distance_km=haversine_km,
        dynamics: Optional[PlaceDynamics] = None,
    ):
        super().__init__(name="google_maps", catalog=catalog, dynamics=dynamics)
        weight_sum = prominence_weight + relevance_weight + proximity_weight
        self.prominence_weight = prominence_weight / weight_sum
        self.relevance_weight = relevance_weight / weight_sum
        self.proximity_weight = proximity_weight / weight_sum
        self.personalization_weight = max(0.0, min(0.35, personalization_weight))
        self.distance_scale_km = max(0.1, distance_scale_km)
        self.coord_scale_km = max(1e-4, coord_scale_km)
        # Straight-line distance between two (lat, lon) tuples, in km.
        self.coord_distance_km = coord_distance_km
        # Precompute each place's normalized keyword set once (it never changes),
        # so relevance scoring doesn't rebuild it on every candidate × user × day.
        self._place_tokens: Dict[str, frozenset] = {
            p.place_id: _normalize_tokens(p.keywords) for p in self.catalog
        }

    def _prominence_scores(self, places: Sequence[Place]) -> Dict[str, float]:
        if not places:
            return {}
        rating_signal = [max(0.0, min(5.0, self._rating(p))) / 5.0 for p in places]
        review_signal_raw = [math.log1p(max(0, self._review_count(p))) for p in places]
        review_signal = _normalize(review_signal_raw)
        prominence = [
            0.55 * rating_signal[i] + 0.45 * review_signal[i]
            for i in range(len(places))
        ]
        return {places[i].place_id: prominence[i] for i in range(len(places))}

    def _query_interest_sets(self, user: UserContext, leisure_subtype: str):
        """Normalized (query_set, interest_set) for a recommend() call — built
        once per call, not once per candidate."""
        query_tokens = list(user.query_keywords)
        if not query_tokens:
            query_tokens = list(LEISURE_SUBTYPE_TO_DEFAULT_KEYWORDS.get(leisure_subtype, ()))
        return _normalize_tokens(query_tokens), _normalize_tokens(user.interest_keywords)

    def _relevance_from_sets(self, place: Place, query_set: frozenset, interest_set: frozenset) -> float:
        pset = self._place_tokens.get(place.place_id) or _normalize_tokens(place.keywords)
        return 0.75 * _jaccard(pset, query_set) + 0.25 * _jaccard(pset, interest_set)

    def _relevance_score(self, place: Place, user: UserContext, leisure_subtype: str) -> float:
        query_set, interest_set = self._query_interest_sets(user, leisure_subtype)
        return self._relevance_from_sets(place, query_set, interest_set)

    def _proximity_score(self, place: Place, user: UserContext) -> float:
        dist_km = self.coord_distance_km(user.location, place.location) * self.coord_scale_km
        return math.exp(-dist_km / self.distance_scale_km)

    def recommend(self, user: UserContext, leisure_subtype: str, top_k: int = 5) -> List[Recommendation]:
        candidates = self._filter_by_subtype(leisure_subtype)
        if not candidates:
            return []
        prominence_by_id = self._prominence_scores(candidates)
        # Query/interest token sets are identical for every candidate in this
        # call — build them once here instead of per place inside the loop.
        query_set, interest_set = self._query_interest_sets(user, leisure_subtype)
        scored: List[Recommendation] = []
        for place in candidates:
            prominence = prominence_by_id.get(place.place_id, 0.0)
            relevance = self._relevance_from_sets(place, query_set, interest_set)
            proximity = self._proximity_score(place, user)
            base_score = (
                self.prominence_weight * prominence
                + self.relevance_weight * relevance
                + self.proximity_weight * proximity
            )
            personalized = self._personalization_score(user.user_id, place)
            score = (1.0 - self.personalization_weight) * base_score + self.personalization_weight * personalized
            scored.append(
                Recommendation(
                    source=self.name,
                    place=place,
                    score=score,
                    components={
                        "prominence": prominence,
                        "relevance": relevance,
                        "proximity": proximity,
                        "personalization": personalized,
                    },
                )
            )
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[: max(1, top_k)]


class PopularityRecommender(RecommenderSystem):
    """Popularity-only ranking (for OpenTable, Spotify/Ticketmaster, ClassPass)."""

    def __init__(
        self,
        name: str,
        catalog: Sequence[Place],
        rating_weight: float = 0.25,
        review_weight: float = 0.35,
        popularity_weight: float = 0.40,
        personalization_weight: float = 0.12,
        dynamics: Optional[PlaceDynamics] = None,
    ):
        super().__init__(name=name, catalog=catalog, dynamics=dynamics)
        weight_sum = rating_weight + review_weight + popularity_weight
        self.rating_weight = rating_weight / weight_sum
        self.review_weight = review_weight / weight_sum
        self.popularity_weight = popularity_weight / weight_sum
        self.personalization_weight = max(0.0, min(0.35, personalization_weight))

    def _popularity_score(self, place: Place) -> float:
        rating_term = max(0.0, min(5.0, self._rating(place))) / 5.0
        review_term = math.log1p(max(0, self._review_count(place)))
        pop_term = math.log1p(max(0.0, self._popularity(place)))
        # Keep this popularity-focused: no proximity/relevance terms here.
        return (
            self.rating_weight * rating_term
            + self.review_weight * review_term
            + self.popularity_weight * pop_term
        )

    def recommend(self, user: UserContext, leisure_subtype: str, top_k: int = 5) -> List[Recommendation]:
        candidates = self._filter_by_subtype(leisure_subtype)
        if not candidates:
            return []
        raw_scores = [self._popularity_score(p) for p in candidates]
        norm_scores = _normalize(raw_scores)
        scored = []
        for i, place in enumerate(candidates):
            personalized = self._personalization_score(user.user_id, place)
            score = (1.0 - self.personalization_weight) * norm_scores[i] + self.personalization_weight * personalized
            scored.append(
                Recommendation(
                    source=self.name,
                    place=place,
                    score=score,
                    components={"popularity": norm_scores[i], "personalization": personalized},
                )
            )
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[: max(1, top_k)]


@dataclass(frozen=True)
class RecommenderConfig:
    """A recommender the user built: four base weights, the personalization
    weight lambda, and two shapes.

    The score is Uğurel & Yabe (2026) Eq. 11, ``(1 - lambda) * B + lambda * P``:
    ``B`` is the convex combination of the base components (their weights are
    renormalized among themselves), ``P`` the learned personalization score.
    Every component is bounded in [0, 1], so the score is in [0, 1] **for every
    configuration**. That is what makes scores comparable — see the class
    docstring of :class:`ConfigurableRecommender` for why the previous design
    was not.

    There is no reviews component. The review count was a synthetic draw plus
    one review per like or dislike, so the only part of it that moved during a
    run was a count of accepted-recommendation visits: popularity filtered to
    recommended trips, on a log scale where it barely moved at all.
    """

    label: str = "Custom RS"
    w_rating: float = 0.20
    w_relevance: float = 0.10
    w_proximity: float = 0.25
    w_popularity: float = 0.20
    #: lambda of Eq. 11, in [0, 1]: the share of the score that is
    #: personalization. Independent of the base weights, so moving a base
    #: weight never changes it.
    personalization_lambda: float = 0.10
    #: Proximity decays as exp(-d / distance_scale_km).
    distance_scale_km: float = 5.0
    #: Exponent on relative footfall. 0 ignores popularity entirely (the term
    #: becomes a constant), 1 is linear in relative footfall, >1 concentrates
    #: demand on whatever is already winning. This is the dial on the
    #: rich-get-richer loop.
    popularity_gamma: float = 1.0
    #: The user model (RecommenderSystem._personalization_parts): how many
    #: pseudo-observations at the prior like rate an estimate starts from —
    #: smaller learns from less evidence — and the size of the bonus for kinds
    #: of venue the user has rarely been shown.
    prior_strength: float = 2.0
    exploration: float = 0.10
    #: Uniform-random ranking, ignoring every weight above. The control arm.
    random_ranking: bool = False


#: Named starting points for the builder. Each is a set of values for the SAME
#: knobs — the platforms differ by which weights are zero, not by having
#: different machinery. "Proximity-led" (the Google Maps-style ranking) has no
#: footfall term; "Footfall-led" (the OpenTable-style one) has no proximity
#: term. That is exactly the design difference the two original classes
#: encoded.
#:
#: Each preset's lambda is the personalization share it had when its six
#: weights summed to one, so personalization keeps exactly the share it had.
#: The base weights are the old ones with reviews dropped; they renormalize
#: among themselves.
RECOMMENDER_PRESETS: Dict[str, Dict[str, float]] = {
    "Proximity-led": {
        "w_rating": 0.25, "w_relevance": 0.10,
        "w_proximity": 0.35, "w_popularity": 0.00, "personalization_lambda": 0.10,
        "distance_scale_km": 5.0, "popularity_gamma": 1.0,
    },
    "Footfall-led": {
        "w_rating": 0.20, "w_relevance": 0.10,
        "w_proximity": 0.00, "w_popularity": 0.35, "personalization_lambda": 0.10,
        "distance_scale_km": 5.0, "popularity_gamma": 1.0,
    },
    "Balanced hybrid": {
        "w_rating": 0.18, "w_relevance": 0.10,
        "w_proximity": 0.25, "w_popularity": 0.18, "personalization_lambda": 0.15,
        "distance_scale_km": 5.0, "popularity_gamma": 1.0,
    },
    # Proximity lowered 0.20 -> 0.10 on 2026-10-22: net utility is mostly travel
    # cost, so at 0.20 the ungated ranking was already close to welfare-optimal
    # and the gates had little to improve on. Raised to 0.115 (25% of the base
    # score) on 2026-10-23, which puts Standard RS at a mean eval-day utility of
    # 0.226 (2,000 agents x 30 days, 8 metros x 2 seeds; 0.10 gave 0.191, 0.12
    # gave 0.233). Raised to 0.16 (31%) on 2026-11-18, after the activity
    # benefit gained live popularity (params.ACTIVITY_BENEFIT): at 0.115 the
    # popularity term locked Standard RS onto each subtype's busiest venue,
    # however far, and it fell below No RS in all 8 metros. Pilot (Houston, LA,
    # Miami, NYC x 2 seeds, 2,000 agents x 30 days), mean eval-day utility of
    # Standard / No RS 0.290: 0.115 -> 0.176, 0.14 -> 0.273, 0.16 -> 0.320,
    # 0.20 -> 0.372 (as high as PUP). 0.16 is the smallest value that beats No
    # RS in every pilot metro with No RS < Standard < PUP < RM < Oracle in each.
    # Studies run at other values stay in the website's Storage tab.
    "Personalized": {
        "w_rating": 0.15, "w_relevance": 0.10,
        "w_proximity": 0.16, "w_popularity": 0.10, "personalization_lambda": 0.35,
        "distance_scale_km": 5.0, "popularity_gamma": 1.0,
    },
    "Viral": {
        "w_rating": 0.10, "w_relevance": 0.05,
        "w_proximity": 0.10, "w_popularity": 0.60, "personalization_lambda": 0.05,
        "distance_scale_km": 5.0, "popularity_gamma": 2.0,
    },
    "Random": {"random_ranking": True},
}


class ConfigurableRecommender(RecommenderSystem):
    """One scorer: four base components and personalization, each in [0, 1].

    ``score = (1 - λ) · B + λ · P`` (Uğurel & Yabe 2026, Eq. 11), with
    ``B = Σ wᵢ · cᵢ`` over the base components and ``Σ wᵢ = 1``, so the score is
    itself in [0, 1] no matter how it is configured.

    That bound is the point. The two recommenders this replaces were not
    comparable: ``PopularityRecommender`` min-max normalized its output, so its
    top candidate always scored ~1.0, while ``GoogleMapsReplica`` emitted a raw
    weighted sum topping out near 0.75. Since the agent takes a raw ``max`` over
    every platform's output, the popularity platform structurally won every
    contest it entered — a scale artifact, not a behavioural result. It also
    leaked into acceptance, because eta reads ``score - 0.5``.

    Components:

    ``rating``          effective stars / 5 — moves as agents like and dislike.
    ``relevance``       category fit; near-constant within a subtype by design.
    ``proximity``       ``exp(-d / distance_scale_km)``, straight-line.
    ``popularity``      relative footfall ``(v / v_max) ** popularity_gamma``.
    ``personalization`` learned per-agent affinity, the only personal channel.
                        Weighted by λ, outside the base combination.
    """

    def __init__(
        self,
        catalog: Sequence[Place],
        config: Optional[RecommenderConfig] = None,
        dynamics: Optional[PlaceDynamics] = None,
        coord_distance_km=haversine_km,
    ):
        cfg = config or RecommenderConfig()
        super().__init__(
            name=cfg.label,
            catalog=catalog,
            dynamics=dynamics,
            prior_strength=cfg.prior_strength,
            exploration=cfg.exploration,
        )
        self.config = cfg
        raw = {
            "rating": max(0.0, cfg.w_rating),
            "relevance": max(0.0, cfg.w_relevance),
            "proximity": max(0.0, cfg.w_proximity),
            "popularity": max(0.0, cfg.w_popularity),
        }
        total = sum(raw.values())
        # An all-zero weight vector would make every candidate's base score 0
        # and the ranking an artifact of catalog order; fall back to uniform.
        self.base_weights = (
            {k: v / total for k, v in raw.items()}
            if total > 0
            else {k: 1.0 / len(raw) for k in raw}
        )
        self.personalization_lambda = max(0.0, min(1.0, cfg.personalization_lambda))
        self.distance_scale_km = max(0.1, cfg.distance_scale_km)
        self.popularity_gamma = max(0.0, cfg.popularity_gamma)
        self.random_ranking = bool(cfg.random_ranking)
        self.coord_distance_km = coord_distance_km
        self._place_tokens: Dict[str, frozenset] = {
            p.place_id: _normalize_tokens(p.keywords) for p in self.catalog
        }

    # ── Components (each returns a value in [0, 1]) ──────────────────────────

    def _rating_component(self, place: Place) -> float:
        return max(0.0, min(5.0, self._rating(place))) / 5.0

    def _relevance_component(
        self, place: Place, query_set: frozenset, interest_set: frozenset
    ) -> float:
        tokens = self._place_tokens.get(place.place_id) or _normalize_tokens(place.keywords)
        return 0.75 * _jaccard(tokens, query_set) + 0.25 * _jaccard(tokens, interest_set)

    def _proximity_component(self, place: Place, user: UserContext) -> float:
        dist_km = self.coord_distance_km(user.location, place.location)
        return math.exp(-dist_km / self.distance_scale_km)

    def _popularity_components(
        self, places: Sequence[Place]
    ) -> Optional[Dict[str, float]]:
        """Relative footfall raised to gamma, or ``None`` when uninformative.

        Relative to the busiest candidate rather than to an absolute scale, so
        the term keeps discriminating as footfall accumulates over a run.

        Before anyone has been anywhere, every candidate has zero footfall and
        the signal does not exist yet. Returning ``None`` rather than a column of
        zeros matters: a zero would be *averaged in* as though the platform had
        looked and found nothing to like, capping a recommender that puts 60% of
        its weight on popularity at a score of 0.40 on day one. Because eta reads
        ``score - 0.5``, that would depress its acceptance rate for the whole
        cold-start period — a weight-allocation artifact masquerading as a
        behavioural difference between arms. The caller instead drops the term
        and renormalizes over the components that do exist.
        """
        shares = self._popularity_shares(places)
        if shares is None:
            return None
        return {
            places[i].place_id: shares[i] ** self.popularity_gamma
            for i in range(len(places))
        }

    def _popularity_shares(self, places: Sequence[Place]) -> Optional[List[float]]:
        """Footfall relative to the busiest of ``places`` (None before any
        footfall): the popularity the agents' activity benefit uses."""
        if self.dynamics is not None:
            return self.dynamics.popularity_shares(places)
        raw = [max(0.0, p.popularity) for p in places]
        peak = max(raw) if raw else 0.0
        if peak <= 0.0:
            return None
        return [r / peak for r in raw]

    def _quality(self, place: Place) -> float:
        """The venue's rating on the activity benefit's quality scale."""
        if self.dynamics is not None:
            return self.dynamics.quality(place)
        return venue_quality(place.rating)

    def _query_interest_sets(self, user: UserContext, leisure_subtype: str):
        query_tokens = list(user.query_keywords) or list(
            LEISURE_SUBTYPE_TO_DEFAULT_KEYWORDS.get(leisure_subtype, ())
        )
        return _normalize_tokens(query_tokens), _normalize_tokens(user.interest_keywords)

    def _random_score(self, user_id: int, place_id: str) -> float:
        """Stable pseudo-random score for the control arm.

        Hashed rather than drawn from an RNG so it does not consume the
        simulation's random stream — a control condition must not shift every
        downstream draw and thereby change the agents' behaviour it is meant to
        be a baseline for.
        """
        digest = hashlib.md5(f"{user_id}|{place_id}".encode("utf-8")).hexdigest()[:8]
        return int(digest, 16) / 0xFFFFFFFF

    def recommend(
        self, user: UserContext, leisure_subtype: str, top_k: int = 5
    ) -> List[Recommendation]:
        candidates = self._filter_by_subtype(leisure_subtype)
        if not candidates:
            return []

        if self.random_ranking:
            scored = [
                Recommendation(
                    source=self.name,
                    place=p,
                    score=self._random_score(user.user_id, p.place_id),
                    components={"random": 1.0},
                )
                for p in candidates
            ]
            scored.sort(key=lambda r: (-r.score, r.place.place_id))
            return scored[: max(1, top_k)]

        # Footfall shares once: the ranking's popularity term is the share
        # raised to gamma (_popularity_components), and the plain share is
        # reported for the welfare layer.
        shares = self._popularity_shares(candidates)
        share_by_id = (
            {p.place_id: sh for p, sh in zip(candidates, shares)} if shares is not None else {}
        )
        popularity_by_id = (
            {pid: sh ** self.popularity_gamma for pid, sh in share_by_id.items()}
            if shares is not None else None
        )
        query_set, interest_set = self._query_interest_sets(user, leisure_subtype)

        # Base score over the components that carry signal. On a cold start
        # the popularity column does not exist yet, so its weight is
        # redistributed across the other base components rather than counted
        # as a zero — keeping B, and so the score, on the same [0, 1] scale for
        # every configuration, which is what the cross-arm comparison and eta's
        # quality term both depend on. The redistribution stays inside B:
        # lambda is the same on day one as on every other day.
        w = dict(self.base_weights)
        cold_start_blind = False
        if popularity_by_id is None:
            popularity_weight = w.pop("popularity", 0.0)
            remaining = sum(w.values())
            if remaining > 0:
                w = {k: v / remaining for k, v in w.items()}
            elif popularity_weight > 0:
                # A pure-popularity base before anyone has been anywhere has
                # nothing whatsoever to rank on. Scoring every candidate
                # equally is correct, but it cannot be left there: the sort
                # below breaks ties on place_id, so every agent would be handed
                # the same alphabetically-first POI, that POI would take the
                # whole first day's footfall, and it would then lead the
                # popularity term forever. The run would show massive
                # concentration produced entirely by a tie-break. Fall back to
                # the per-user random order for B until footfall exists.
                cold_start_blind = True
        lam = self.personalization_lambda

        scored: List[Recommendation] = []
        for place in candidates:
            taste_estimate, personalization = self._personalization_parts(user.user_id, place)
            components = {
                "rating": self._rating_component(place),
                "relevance": self._relevance_component(place, query_set, interest_set),
                "proximity": self._proximity_component(place, user),
                "popularity": (
                    popularity_by_id.get(place.place_id, 0.0)
                    if popularity_by_id is not None
                    else 0.0
                ),
                "personalization": personalization,
                # Not part of the score: the same belief without the
                # exploration bonus, for the welfare layer.
                "taste_estimate": taste_estimate,
                # Not part of the score either: the venue's quality and
                # popularity as the agents' activity benefit measures them
                # (params.ACTIVITY_BENEFIT), for the welfare layer's V-hat.
                "venue_quality": self._quality(place),
                "venue_popularity": share_by_id.get(place.place_id, 0.0),
            }
            base = (
                self._random_score(user.user_id, place.place_id)
                if cold_start_blind
                else sum(weight * components[k] for k, weight in w.items())
            )
            score = (1.0 - lam) * base + lam * components["personalization"]
            scored.append(
                Recommendation(
                    source=self.name, place=place, score=score, components=components
                )
            )
        # Tie-break on place_id: ties are common (identical synthetic ratings,
        # zero footfall on day 1) and Python's sort is stable, so without this
        # the winner would be decided by catalog order.
        scored.sort(key=lambda r: (-r.score, r.place.place_id))
        return scored[: max(1, top_k)]


class SingleRecommenderOrchestrator:
    """Adapts one :class:`ConfigurableRecommender` to the orchestrator interface.

    The four "platforms" of :class:`LeisureRSOrchestrator` were two algorithms
    wearing four badges — ``opentable``, ``spotify_ticketmaster`` and
    ``classpass`` were the same class with the same config, differing only in
    which subtype routed to them. A study arm is now one algorithm serving every
    subtype, which is what makes a row of the results table mean one thing.
    """

    def __init__(self, recommender: ConfigurableRecommender):
        self.recommender = recommender

    @property
    def name(self) -> str:
        return self.recommender.name

    def recommend(
        self, user: UserContext, leisure_subtype: str, top_k_per_system: int = 5
    ) -> Dict[str, List[Recommendation]]:
        return {
            self.recommender.name: self.recommender.recommend(
                user, leisure_subtype, top_k=top_k_per_system
            )
        }

    def record_feedback(
        self,
        user_id: int,
        source: str,
        place_id: str,
        liked: bool,
        feedback_strength: float = 1.0,
    ) -> None:
        del source  # single recommender: the source is always this one
        self.recommender.record_feedback(
            user_id=user_id,
            place_id=place_id,
            liked=liked,
            feedback_strength=feedback_strength,
        )


class LeisureRSOrchestrator:
    """Routes each leisure subtype to the requested recommender platforms."""

    def __init__(
        self,
        google_maps_rs: GoogleMapsReplica,
        opentable_rs: PopularityRecommender,
        spotify_ticketmaster_rs: PopularityRecommender,
        classpass_rs: PopularityRecommender,
    ):
        self.google_maps_rs = google_maps_rs
        self.opentable_rs = opentable_rs
        self.spotify_ticketmaster_rs = spotify_ticketmaster_rs
        self.classpass_rs = classpass_rs

    def recommend(
        self,
        user: UserContext,
        leisure_subtype: str,
        top_k_per_system: int = 5,
    ) -> Dict[str, List[Recommendation]]:
        """Return recommendations by platform for a leisure subtype."""
        out: Dict[str, List[Recommendation]] = {}
        if leisure_subtype in {"food_takeout", "food_dine_in"}:
            out[self.google_maps_rs.name] = self.google_maps_rs.recommend(user, leisure_subtype, top_k_per_system)
            out[self.opentable_rs.name] = self.opentable_rs.recommend(user, leisure_subtype, top_k_per_system)
        elif leisure_subtype == "live_music":
            out[self.spotify_ticketmaster_rs.name] = self.spotify_ticketmaster_rs.recommend(
                user, leisure_subtype, top_k_per_system
            )
        elif leisure_subtype == "workout_or_run":
            out[self.classpass_rs.name] = self.classpass_rs.recommend(user, leisure_subtype, top_k_per_system)
        elif leisure_subtype in {"museum", "cafe_friend", "park"}:
            out[self.google_maps_rs.name] = self.google_maps_rs.recommend(user, leisure_subtype, top_k_per_system)
        return out

    def record_feedback(
        self,
        user_id: int,
        source: str,
        place_id: str,
        liked: bool,
        feedback_strength: float = 1.0,
    ) -> None:
        """Update the corresponding recommender's user model from feedback."""
        recommender = None
        if source == self.google_maps_rs.name:
            recommender = self.google_maps_rs
        elif source == self.opentable_rs.name:
            recommender = self.opentable_rs
        elif source == self.spotify_ticketmaster_rs.name:
            recommender = self.spotify_ticketmaster_rs
        elif source == self.classpass_rs.name:
            recommender = self.classpass_rs
        if recommender is None:
            return
        recommender.record_feedback(
            user_id=user_id,
            place_id=place_id,
            liked=liked,
            feedback_strength=feedback_strength,
        )


def build_recommender_stack(
    catalog: Sequence[Place],
    google_maps_config: Dict[str, float] | None = None,
    popularity_config: Dict[str, float] | None = None,
    dynamics: Optional[PlaceDynamics] = None,
) -> LeisureRSOrchestrator:
    """Convenience builder for the RS stack using a shared place catalog.

    ``dynamics`` (one shared :class:`PlaceDynamics`) makes every platform score
    with the live visit/feedback-driven rating, review count, and popularity.
    """
    google_maps_config = google_maps_config or {}
    popularity_config = popularity_config or {}
    return LeisureRSOrchestrator(
        google_maps_rs=GoogleMapsReplica(catalog=catalog, dynamics=dynamics, **google_maps_config),
        opentable_rs=PopularityRecommender(
            name="opentable", catalog=catalog, dynamics=dynamics, **popularity_config
        ),
        spotify_ticketmaster_rs=PopularityRecommender(
            name="spotify_ticketmaster", catalog=catalog, dynamics=dynamics, **popularity_config
        ),
        classpass_rs=PopularityRecommender(
            name="classpass", catalog=catalog, dynamics=dynamics, **popularity_config
        ),
    )

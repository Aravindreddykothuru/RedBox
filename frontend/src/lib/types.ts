// Mirrors the API's Pydantic schemas (backend/app/schemas.py).

export type Movie = {
  movie_id: number;
  title: string;
  year: number | null;
  genres: string[];
  popularity: number | null;
  language?: string | null; // its original language, e.g. "Telugu"
  poster_url: string | null;
};

export type MovieDetail = Movie & {
  overview: string | null;
  overview_source?: string | null; // "wikipedia" or "tmdb"
  tagline: string | null;
  runtime: number | null;
  cast: string[];
  directors?: string[]; // knowledge graph (Wikidata)
  music?: string[];
  keywords: string[];
  avg_rating: number | null;
  n_ratings: number | null;
  tmdb_id: number | null;
  imdb_id: string | null;
  your_rating: number | null;
  in_watchlist: boolean;
};

export type Recommendation = Movie & { score: number; reason: string };

export type RatedMovie = Movie & { rating: number; rated_at: string };

export type MoviePage = { total: number; items: Movie[] };

export type FeedRow = { key: string; title: string; items: Recommendation[] };

export type Feed = { rows: FeedRow[] };

export type Profile = {
  display_name: string | null;
  favorite_genres: string[];
  languages: string[]; // the film languages every list keeps to (empty: all)
  onboarded: boolean;
  n_ratings: number;
  n_watched: number; // films from an imported watch history
};

// "Why this pick?": the ranker's score for one film, split by signal (TreeSHAP)
export type WhyOut = {
  available: boolean;
  rank: number | null;
  candidates: number | null;
  proposed_by: string[];
  parts: { signal: string; contribution: number; share: number }[];
};

// Watch-history import (Netflix, IMDb, Letterboxd): /me/import/preview, then /me/import
export type ImportSource = "netflix" | "imdb" | "letterboxd";
export type ImportKind = "rating" | "watched" | "watchlist";
export type ImportMatch = {
  movie: Movie;
  kind: ImportKind;
  rating: number | null;
  at: string | null;
  source_title: string; // the title as the other service wrote it
  times: number; // viewings or ratings (rewatches)
  already: boolean; // already rated or imported in Red Box
};
export type ImportPreview = {
  source: ImportSource;
  rows: number;
  tv_skipped: number;
  short_skipped: number;
  unmatched_count: number;
  unmatched_sample: string[];
  items: ImportMatch[];
};
export type ImportResult = { ratings: number; watched: number; watchlist: number; unchanged: number };
export type WatchedMovie = Movie & { watched_at: string; source: ImportSource; times: number };

export type Health = {
  status: string;
  dataset: string;
  bundle_created: string;
  n_items: number;
  n_films?: number;
  models: string[];
  semantic_search: boolean;
  serving_test_metrics: Record<string, number>;
};

export type LabUser = { user_id: number; n_liked: number };

export type LabCompare = { history: Movie[]; models: Record<string, Recommendation[]> };

export type OfflineRow = Record<string, string | number | null>;

export type LabMetrics = {
  serving_model: Record<string, number>;
  offline: OfflineRow[];
};

// GET /movies/{id}/watch: where a film can be watched in a country (backend app/watch.py)
export type WatchOffer = {
  service: string;
  kind: "stream" | "free" | "ads" | "rent" | "buy" | "page";
  url: string;
  direct: boolean; // the film's own page on the service (else JustWatch's list)
  logo: string | null;
};
export type WatchInfo = {
  region: string;
  source: "justwatch" | "wikidata" | "none";
  offers: WatchOffer[];
  more_url: string;
  trailer_url: string;
  checked_at: string | null;
};

// serving/beyond.py: versions in other languages, the taste bridge, "what if", steering, private mode
export type FilmVersion = {
  title: string;
  year: number | null;
  language: string | null;
  movie_id: number | null; // in Red Box
  url: string | null; // its Wikipedia article when Red Box does not have it
};
export type VersionsOut = { language: string | null; versions: FilmVersion[] };
export type LanguageCount = { language: string; films: number };
export type BridgeOut = { language: string | null; languages: LanguageCount[]; items: Recommendation[] };
export type WhatIfOut = {
  rank: number;
  candidates: number;
  without: { movie: Movie; rank: number | null }[]; // biggest effect first; null: out of your picks
};
export type SteerIn = {
  more: number[];
  less: number[];
  era: number;
  popularity: number;
  genres_up: string[];
  genres_down: string[];
  k: number;
};
export type TasteOut = {
  films: number;
  genres: { name: string; share: number }[];
  directors: { name: string; films: number }[];
  actors: { name: string; films: number }[];
  languages: { name: string; share: number }[];
  decades: { name: string; share: number }[];
  mainstream: number | null; // 0 very niche, 1 very mainstream
};
// GET /private/model.json: films are [movie_id, title, year, genres, has_poster, popularity]
export type PrivateFilm = [number, string, number | null, string[], boolean, number];
export type PrivateModel = {
  version: string;
  dim: number;
  n_model: number;
  alpha: number;
  gram: number[];
  films: PrivateFilm[];
};

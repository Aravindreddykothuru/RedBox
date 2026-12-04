"use client";

import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { Minus, Plus, X } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { MovieCard, MovieGrid } from "@/components/movie-card";
import { RowSkeleton } from "@/components/movie-row";
import { RequireSession } from "@/components/require-session";
import { Button, ButtonLink, EmptyState, ErrorState, PageHeader, Skeleton } from "@/components/ui";
import { api } from "@/lib/api";
import { useMyRatings } from "@/lib/hooks";
import { useI18n } from "@/lib/i18n";
import type { Session } from "@/lib/session";
import type { Movie, MoviePage, Recommendation, SteerIn, TasteOut } from "@/lib/types";

type Turn = "up" | "down";
type Picked = { movie_id: number; title: string };
const NEUTRAL = { era: 0, popularity: 0 };

export function TuneView() {
  return <RequireSession why="to tune your picks">{(s) => <Tune session={s} />}</RequireSession>;
}

/** Steer your own picks. The left side shows what Red Box thinks your taste is (genres, people, languages,
 *  decades, how mainstream); the right side turns it: more or less like some films, newer or older, more
 *  popular or more niche, genres up or down. The list below follows every change (POST
 *  /recommendations/steer). Nothing is saved: leaving the page leaves your usual picks as they were. */
function Tune({ session }: { session: Session }) {
  const { t } = useI18n();
  const taste = useQuery({ queryKey: ["taste", session.userId], queryFn: () => api<TasteOut>("/me/taste") });
  const [dial, setDial] = useState(NEUTRAL);
  const [genres, setGenres] = useState<Record<string, Turn>>({});
  const [more, setMore] = useState<Picked[]>([]);
  const [less, setLess] = useState<Picked[]>([]);
  const body: SteerIn = useMemo(
    () => ({
      more: more.map((m) => m.movie_id),
      less: less.map((m) => m.movie_id),
      era: dial.era,
      popularity: dial.popularity,
      genres_up: Object.keys(genres).filter((g) => genres[g] === "up"),
      genres_down: Object.keys(genres).filter((g) => genres[g] === "down"),
      k: 28,
    }),
    [more, less, dial, genres],
  );
  const steered = useDebounced(body, 300);
  const picks = useQuery({
    queryKey: ["steer", session.userId, steered],
    queryFn: () => api<Recommendation[]>("/recommendations/steer", { method: "POST", body: steered }),
    placeholderData: keepPreviousData,
    enabled: (taste.data?.films ?? 0) > 0,
  });
  const reset = () => {
    setDial(NEUTRAL);
    setGenres({});
    setMore([]);
    setLess([]);
  };
  const changed = more.length + less.length + Object.keys(genres).length > 0 || dial.era !== 0 || dial.popularity !== 0;

  if (taste.isError) return <div className="pt-10"><ErrorState error={taste.error} retry={() => taste.refetch()} /></div>;
  return (
    <div className="pb-8">
      <PageHeader title={t("tune.title")}>{t("tune.intro")}</PageHeader>
      {!taste.data ? (
        <Skeleton className="h-96 w-full" />
      ) : taste.data.films === 0 ? (
        <EmptyState title={t("tune.empty")}>
          <ButtonLink href="/onboarding" className="mt-4">
            {t("home.rateSome")}
          </ButtonLink>
        </EmptyState>
      ) : (
        <>
          <div className="grid items-start gap-6 lg:grid-cols-2">
            <Profile taste={taste.data} />
            <section aria-labelledby="controls-title" className="rounded bg-surface px-5 py-5">
              <div className="flex items-baseline justify-between gap-4">
                <h2 id="controls-title" className="text-base font-semibold">
                  {t("tune.controls")}
                </h2>
                <Button variant="secondary" size="sm" onClick={reset} disabled={!changed}>
                  {t("tune.reset")}
                </Button>
              </div>
              <Dial
                label={t("tune.era")}
                low={t("tune.older")}
                high={t("tune.newer")}
                value={dial.era}
                onChange={(era) => setDial((d) => ({ ...d, era }))}
              />
              <Dial
                label={t("tune.popularity")}
                low={t("tune.niche")}
                high={t("tune.mainstream")}
                value={dial.popularity}
                onChange={(popularity) => setDial((d) => ({ ...d, popularity }))}
              />
              <GenreTurns taste={taste.data} value={genres} onChange={setGenres} />
              <FilmPicker more={more} less={less} setMore={setMore} setLess={setLess} />
            </section>
          </div>
          <section aria-labelledby="tuned-title" className="mt-10">
            <h2 id="tuned-title" className="text-lg font-bold leading-6 sm:text-xl sm:leading-7">
              {t("tune.results")}
            </h2>
            {picks.isError ? <ErrorState error={picks.error} retry={() => picks.refetch()} /> : null}
            {picks.isPending ? (
              <RowSkeleton />
            ) : picks.data ? (
              <div
                aria-busy={picks.isPlaceholderData}
                className={`mt-4 transition-opacity duration-150 ${picks.isPlaceholderData ? "opacity-60" : ""}`}
              >
                <MovieGrid>
                  {picks.data.map((r, i) => (
                    <MovieCard key={r.movie_id} movie={r} source="steer" position={i} rateable width="w-full" />
                  ))}
                </MovieGrid>
              </div>
            ) : null}
          </section>
        </>
      )}
    </div>
  );
}

function useDebounced<T>(value: T, ms: number): T {
  const [out, setOut] = useState(value);
  useEffect(() => {
    const id = window.setTimeout(() => setOut(value), ms);
    return () => window.clearTimeout(id);
  }, [value, ms]);
  return out;
}

/** What Red Box thinks your taste is, from the films you liked. */
function Profile({ taste }: { taste: TasteOut }) {
  const { t, genre } = useI18n();
  const people = [...taste.directors.slice(0, 4), ...taste.actors.slice(0, 4)];
  return (
    <section aria-labelledby="profile-title" className="rounded bg-surface px-5 py-5">
      <h2 id="profile-title" className="text-base font-semibold">
        {t("tune.profile")}
      </h2>
      <div className="mt-4 grid gap-6 sm:grid-cols-2">
        <Shares title={t("tune.genres")} rows={taste.genres.slice(0, 7).map((g) => ({ ...g, name: genre(g.name) }))} />
        <div className="space-y-6">
          <Shares title={t("tune.languages")} rows={taste.languages.slice(0, 4).map((g) => ({ ...g, name: genre(g.name) }))} />
          <Shares title={t("tune.decades")} rows={taste.decades.slice(0, 4)} />
        </div>
      </div>
      {people.length ? (
        <div className="mt-6">
          <h3 className="text-[13px] text-muted">{t("tune.people")}</h3>
          <ul className="mt-2 flex flex-wrap gap-2">
            {people.map((p) => (
              <li key={p.name} className="inline-flex h-8 items-center gap-2 rounded border border-line-strong px-3 text-[13px]">
                <span className="text-ink">{p.name}</span>
                <span className="tabular-nums text-muted">{p.films}</span>
              </li>
            ))}
          </ul>
        </div>
      ) : null}
      {taste.mainstream !== null ? (
        <div className="mt-6">
          <div className="flex justify-between text-[13px] text-muted">
            <span>{t("tune.niche")}</span>
            <span>{t("tune.mainstream")}</span>
          </div>
          <div className="relative mt-2 h-2 rounded-full bg-white/10" role="img" aria-label={`${t("tune.mainstream")} ${Math.round(taste.mainstream * 100)}%`}>
            <span
              className="absolute top-1/2 h-4 w-4 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-black bg-accent"
              style={{ left: `${Math.min(98, Math.max(2, taste.mainstream * 100))}%` }}
            />
          </div>
        </div>
      ) : null}
    </section>
  );
}

function Shares({ title, rows }: { title: string; rows: { name: string; share: number }[] }) {
  if (!rows.length) return null;
  const widest = Math.max(...rows.map((r) => r.share));
  return (
    <div>
      <h3 className="text-[13px] text-muted">{title}</h3>
      <ul className="mt-2 space-y-2">
        {rows.map((r, i) => (
          <li key={r.name} className="grid grid-cols-[minmax(0,1fr)_72px_40px] items-center gap-3 text-[13px]">
            <span className="truncate text-ink-2">{r.name}</span>
            <span className="h-2 overflow-hidden rounded-full bg-white/10" aria-hidden>
              <span
                className={`block h-full rounded-full ${i === 0 ? "bg-accent" : "bg-white/40"}`}
                style={{ width: `${Math.max(6, (r.share / widest) * 100)}%` }}
              />
            </span>
            <span className="text-right tabular-nums text-ink">{Math.round(r.share * 100)}%</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

function Dial({
  label,
  low,
  high,
  value,
  onChange,
}: {
  label: string;
  low: string;
  high: string;
  value: number;
  onChange: (v: number) => void;
}) {
  return (
    <label className="mt-6 flex flex-col gap-1">
      <span className="text-[13px] font-medium text-ink-2">{label}</span>
      <input
        type="range"
        min={-1}
        max={1}
        step={0.25}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        aria-label={label}
        aria-valuetext={value === 0 ? label : `${value < 0 ? low : high} ${Math.abs(value * 100)}%`}
      />
      <span className="flex justify-between text-xs text-muted">
        <span>{low}</span>
        <span>{high}</span>
      </span>
    </label>
  );
}

/** Each genre cycles: as usual, more, less. Your own genres come first. */
function GenreTurns({
  taste,
  value,
  onChange,
}: {
  taste: TasteOut;
  value: Record<string, Turn>;
  onChange: (v: Record<string, Turn>) => void;
}) {
  const { t, genre } = useI18n();
  const all = useQuery({ queryKey: ["genres"], queryFn: () => api<string[]>("/movies/genres"), staleTime: 3_600_000 });
  const mine = taste.genres.map((g) => g.name);
  const names = [...mine, ...(all.data ?? []).filter((g) => !mine.includes(g))].slice(0, 18);
  const cycle = (g: string) => {
    const next = { ...value };
    if (!value[g]) next[g] = "up";
    else if (value[g] === "up") next[g] = "down";
    else delete next[g];
    onChange(next);
  };
  return (
    <div className="mt-6">
      <p className="text-[13px] font-medium text-ink-2">{t("tune.genres")}</p>
      <p className="text-xs text-muted">{t("tune.genreHint")}</p>
      <ul className="mt-2 flex flex-wrap gap-2">
        {names.map((g) => {
          const turn = value[g];
          return (
            <li key={g}>
              <button
                type="button"
                onClick={() => cycle(g)}
                aria-label={`${genre(g)}: ${turn === "up" ? t("tune.more") : turn === "down" ? t("tune.less") : "—"}`}
                className={`inline-flex h-8 items-center gap-1 rounded border px-3 text-[13px] font-medium transition-colors duration-200 ${
                  turn === "up"
                    ? "border-ink bg-ink text-black"
                    : turn === "down"
                      ? "border-line-strong text-muted line-through"
                      : "border-line-strong text-ink-2 hover:border-ink-2 hover:text-ink"
                }`}
              >
                {turn === "up" ? <Plus size={14} strokeWidth={2} /> : turn === "down" ? <Minus size={14} strokeWidth={2} /> : null}
                {genre(g)}
              </button>
            </li>
          );
        })}
      </ul>
    </div>
  );
}

/** More like / less like: films you liked as quick picks, or any film found by title. */
function FilmPicker({
  more,
  less,
  setMore,
  setLess,
}: {
  more: Picked[];
  less: Picked[];
  setMore: (v: Picked[]) => void;
  setLess: (v: Picked[]) => void;
}) {
  const { t } = useI18n();
  const [q, setQ] = useState("");
  const query = useDebounced(q.trim(), 250);
  const ratings = useMyRatings();
  const found = useQuery({
    queryKey: ["tune-search", query],
    queryFn: () => api<MoviePage>("/movies", { query: { q: query, limit: 6 } }),
    enabled: query.length >= 2,
  });
  const chosen = new Set([...more, ...less].map((m) => m.movie_id));
  const options: Movie[] = (
    query.length >= 2 ? (found.data?.items ?? []) : (ratings.data ?? []).filter((r) => r.rating >= 4).slice(0, 6)
  ).filter((m) => !chosen.has(m.movie_id));
  const add = (m: Movie, which: "more" | "less") => {
    const p = { movie_id: m.movie_id, title: m.title };
    if (which === "more") setMore([...more, p].slice(-10));
    else setLess([...less, p].slice(-10));
    setQ("");
  };
  return (
    <div className="mt-6">
      <Chosen label={t("tune.more")} films={more} onRemove={(id) => setMore(more.filter((m) => m.movie_id !== id))} />
      <Chosen label={t("tune.less")} films={less} onRemove={(id) => setLess(less.filter((m) => m.movie_id !== id))} />
      <label className="mt-3 block">
        <span className="text-[13px] font-medium text-ink-2">{t("tune.add")}</span>
        <input
          type="search"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          className="mt-1 h-10 w-full rounded border border-line-strong bg-black/40 px-3 text-[15px] text-ink placeholder:text-muted focus:border-ink-2 focus:outline-none"
          placeholder={t("nav.search")}
        />
      </label>
      {options.length ? (
        <ul className="mt-2 divide-y divide-line rounded border border-line">
          {options.map((m) => (
            <li key={m.movie_id} className="flex items-center gap-3 px-3 py-2 text-[13px]">
              <span className="min-w-0 flex-1 truncate text-ink">
                {m.title} <span className="text-muted">{m.year ?? ""}</span>
              </span>
              <button
                type="button"
                onClick={() => add(m, "more")}
                className="inline-flex h-7 items-center gap-1 rounded border border-line-strong px-2 text-ink-2 hover:border-ink-2 hover:text-ink"
              >
                <Plus size={14} strokeWidth={2} /> {t("tune.more")}
              </button>
              <button
                type="button"
                onClick={() => add(m, "less")}
                className="inline-flex h-7 items-center gap-1 rounded border border-line-strong px-2 text-ink-2 hover:border-ink-2 hover:text-ink"
              >
                <Minus size={14} strokeWidth={2} /> {t("tune.less")}
              </button>
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

function Chosen({ label, films, onRemove }: { label: string; films: Picked[]; onRemove: (id: number) => void }) {
  if (!films.length) return null;
  return (
    <div className="mb-3">
      <p className="text-[13px] font-medium text-ink-2">{label}</p>
      <ul className="mt-1 flex flex-wrap gap-2">
        {films.map((m) => (
          <li key={m.movie_id}>
            <button
              type="button"
              onClick={() => onRemove(m.movie_id)}
              aria-label={`${label}: ${m.title}, remove`}
              className="inline-flex h-8 items-center gap-2 rounded border border-ink bg-ink px-3 text-[13px] font-medium text-black"
            >
              {m.title} <X size={14} strokeWidth={2} />
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}

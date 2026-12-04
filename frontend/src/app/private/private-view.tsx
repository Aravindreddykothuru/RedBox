"use client";

import { useQuery } from "@tanstack/react-query";
import { Plus, ShieldCheck, X } from "lucide-react";
import { useMemo, useState } from "react";
import { Poster } from "@/components/poster";
import { Button, ErrorState, PageHeader, Skeleton } from "@/components/ui";
import { useI18n } from "@/lib/i18n";
import { foldIn, type LoadedModel, loadPrivateModel, searchFilms, topFilms } from "@/lib/private-model";
import { setPrivateState, usePrivateState } from "@/lib/private-store";
import type { Movie, PrivateFilm } from "@/lib/types";

/** Private mode: no account, and the films you like stay on this device (localStorage). The page
 *  downloads the iALS model once and computes picks itself (lib/private-model.ts). Posters are off by
 *  default: loading one asks Red Box's server for it, which would show what you are looking at. */
export function PrivateView() {
  const { t } = useI18n();
  const model = useQuery({
    queryKey: ["private-model"],
    queryFn: ({ signal }) => loadPrivateModel(signal),
    staleTime: Infinity,
    gcTime: Infinity,
    retry: 1,
  });
  const { liked, posters } = usePrivateState();

  const m = model.data;
  const picks = useMemo(() => {
    if (!m) return [];
    const taste = foldIn(m, liked);
    return taste ? topFilms(m, taste, new Set(liked), 24) : [];
  }, [m, liked]);
  const like = (id: number) =>
    setPrivateState((s) => (s.liked.includes(id) ? s : { ...s, liked: [...s.liked, id] }));
  const unlike = (id: number) => setPrivateState((s) => ({ ...s, liked: s.liked.filter((x) => x !== id) }));
  const setPosters = (on: boolean) => setPrivateState((s) => ({ ...s, posters: on }));
  const clear = () => setPrivateState(() => ({ liked: [], posters: false }));

  return (
    <div className="pb-8">
      <PageHeader title={t("private.title")}>
        <p>{t("private.intro")}</p>
        <p className="mt-2 text-[13px] text-muted">{t("private.accuracy")}</p>
      </PageHeader>
      {model.isError ? <ErrorState error={model.error} retry={() => model.refetch()} /> : null}
      {!m && !model.isError ? (
        <div role="status">
          <p className="text-[13px] text-muted">{t("private.loading")}</p>
          <Skeleton className="mt-4 h-96 w-full" />
        </div>
      ) : null}
      {m ? (
        <div className="grid gap-8 lg:grid-cols-[360px_minmax(0,1fr)]">
          <aside className="h-fit space-y-6 rounded bg-surface px-5 py-5">
            <p className="flex items-center gap-2 text-[13px] text-ink-2" data-testid="private-ready">
              <ShieldCheck size={16} strokeWidth={1.5} className="text-muted" />
              {t("private.ready", { n: m.films.length.toLocaleString() })}
            </p>
            <FilmSearch model={m} liked={liked} onLike={like} />
            <div>
              <h2 className="text-[13px] font-medium text-ink-2">{t("private.liked")}</h2>
              {liked.length ? (
                <ul className="mt-2 flex flex-wrap gap-2">
                  {liked.map((id) => {
                    const f = m.films[m.row.get(id) ?? -1];
                    return f ? (
                      <li key={id}>
                        <button
                          type="button"
                          onClick={() => unlike(id)}
                          aria-label={`${t("private.remove")} ${f[1]}`}
                          className="inline-flex h-8 items-center gap-2 rounded border border-line-strong px-3 text-[13px] text-ink hover:border-ink-2"
                        >
                          {f[1]} <X size={14} strokeWidth={2} className="text-muted" />
                        </button>
                      </li>
                    ) : null;
                  })}
                </ul>
              ) : (
                <p className="mt-1 text-[13px] text-muted">{t("private.empty")}</p>
              )}
            </div>
            <div>
              <label className="flex items-center gap-2 text-[13px] text-ink-2">
                <input type="checkbox" checked={posters} onChange={(e) => setPosters(e.target.checked)} />
                {t("private.posters")}
              </label>
              <p className="mt-1 text-xs leading-5 text-muted">{t("private.postersNote")}</p>
            </div>
            <Button variant="secondary" size="sm" onClick={clear} disabled={!liked.length && !posters}>
              {t("private.clear")}
            </Button>
          </aside>
          <section aria-labelledby="private-picks">
            <h2 id="private-picks" className="text-lg font-bold leading-6 sm:text-xl sm:leading-7">
              {t("private.results")}
            </h2>
            {picks.length ? (
              <ul className="mt-4 grid grid-cols-2 gap-x-2 gap-y-8 sm:grid-cols-3 md:grid-cols-4 xl:grid-cols-6" data-testid="private-picks">
                {picks.map((f) => (
                  <li key={f[0]}>
                    <PrivateCard film={f} posters={posters} onLike={() => like(f[0])} />
                  </li>
                ))}
              </ul>
            ) : (
              <p className="mt-2 text-[13px] text-muted">{t("private.empty")}</p>
            )}
          </section>
        </div>
      ) : null}
    </div>
  );
}

function asMovie(f: PrivateFilm, posters: boolean): Movie {
  return {
    movie_id: f[0],
    title: f[1],
    year: f[2],
    genres: f[3],
    popularity: f[5],
    poster_url: posters && f[4] ? `/posters/${f[0]}.webp` : null,
  };
}

function PrivateCard({ film, posters, onLike }: { film: PrivateFilm; posters: boolean; onLike: () => void }) {
  const { genre } = useI18n();
  const movie = asMovie(film, posters);
  return (
    <div>
      <Poster movie={movie} className="shadow-[0_4px_12px_rgb(0_0_0/0.4)]" />
      <div className="mt-3 flex items-start gap-2">
        <div className="min-w-0 flex-1">
          <p data-film-title className="line-clamp-2 text-[13px] font-semibold leading-[18px] text-ink">
            {film[1]}
          </p>
          <p className="text-xs text-muted">
            {film[2] ?? "—"}
            {film[3].length ? ` · ${genre(film[3][0])}` : ""}
          </p>
        </div>
        <button
          type="button"
          onClick={onLike}
          aria-label={`Like ${film[1]}`}
          className="rounded border border-line-strong p-1 text-ink-2 hover:border-ink-2 hover:text-ink"
        >
          <Plus size={16} strokeWidth={1.5} />
        </button>
      </div>
    </div>
  );
}

function FilmSearch({ model, liked, onLike }: { model: LoadedModel; liked: number[]; onLike: (id: number) => void }) {
  const { t } = useI18n();
  const [q, setQ] = useState("");
  const found = useMemo(() => searchFilms(model, q).filter((f) => !liked.includes(f[0])), [model, q, liked]);
  return (
    <div>
      <label className="block">
        <span className="text-[13px] font-medium text-ink-2">{t("private.search")}</span>
        <input
          type="search"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          className="mt-1 h-10 w-full rounded border border-line-strong bg-black/40 px-3 text-[15px] text-ink placeholder:text-muted focus:border-ink-2 focus:outline-none"
          placeholder={t("nav.search")}
        />
      </label>
      {found.length ? (
        <ul className="mt-2 divide-y divide-line rounded border border-line" data-testid="private-search-results">
          {found.map((f) => (
            <li key={f[0]}>
              <button
                type="button"
                onClick={() => {
                  onLike(f[0]);
                  setQ("");
                }}
                className="flex w-full items-center gap-2 px-3 py-2 text-left text-[13px] hover:bg-white/5"
              >
                <Plus size={14} strokeWidth={2} className="shrink-0 text-muted" />
                <span className="min-w-0 flex-1 truncate text-ink">{f[1]}</span>
                <span className="text-muted">{f[2] ?? ""}</span>
              </button>
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

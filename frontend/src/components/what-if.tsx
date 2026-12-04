"use client";

import { useQuery } from "@tanstack/react-query";
import Link from "next/link";
import { useState } from "react";
import { api } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import type { WhatIfOut, WhyOut } from "@/lib/types";

/** "What if?": which of your liked films really cause this recommendation. The ranker runs again without
 *  each liked film most likely to matter, and the film's new rank shows what each one is worth: a
 *  counterfactual explanation, checked rather than guessed. It costs a dozen ranker runs, so it waits for a
 *  click. Shown only when the film is among the viewer's candidates (the same check as "Why this pick?"). */
export function WhatIf({ movieId, userId }: { movieId: number; userId: string }) {
  const { t } = useI18n();
  const [asked, setAsked] = useState(false);
  const why = useQuery({
    queryKey: ["why", movieId, userId],
    queryFn: () => api<WhyOut>(`/recommendations/why/${movieId}`),
  });
  const whatif = useQuery({
    queryKey: ["whatif", movieId, userId],
    queryFn: () => api<WhatIfOut>(`/recommendations/whatif/${movieId}`),
    enabled: asked,
    retry: false,
    staleTime: 300_000,
  });
  if (!why.data?.available) return null;
  const data = whatif.data;
  const rankText = (rank: number | null) => (rank === null ? t("whatif.out") : t("whatif.rank", { rank }));
  const top = data?.without[0];
  const decisive = data && top && (top.rank === null || top.rank - data.rank >= 3);
  const widest = data
    ? Math.max(1, ...data.without.map((w) => (w.rank === null ? data.candidates : w.rank) - data.rank))
    : 1;
  return (
    <section aria-labelledby="whatif-title" className="mt-4 max-w-2xl rounded bg-black/50 px-4 py-4">
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-2">
        <h2 id="whatif-title" className="text-[13px] font-semibold text-accent-text">
          {t("whatif.title")}
        </h2>
        {!asked ? (
          <button
            type="button"
            onClick={() => setAsked(true)}
            className="text-[13px] font-medium text-ink underline underline-offset-4 hover:text-white"
          >
            {t("whatif.ask")}
          </button>
        ) : null}
      </div>
      {asked && whatif.isPending ? (
        <p role="status" className="mt-3 text-[13px] text-muted">
          {t("whatif.loading")}
        </p>
      ) : null}
      {whatif.isError ? <p className="mt-3 text-[13px] text-muted">{t("whatif.none")}</p> : null}
      {data && top ? (
        <>
          <p className="mt-3 text-base text-ink">
            {decisive
              ? t("whatif.cause", { title: top.movie.title, from: data.rank, to: rankText(top.rank) })
              : t("whatif.none")}
          </p>
          <ul className="mt-3 space-y-2">
            {data.without.slice(0, 6).map((w) => {
              const drop = (w.rank === null ? data.candidates : w.rank) - data.rank;
              return (
                <li
                  key={w.movie.movie_id}
                  className="grid grid-cols-[minmax(0,1fr)_96px_minmax(56px,auto)] items-center gap-3 text-[13px] sm:grid-cols-[minmax(0,1fr)_160px_minmax(64px,auto)]"
                >
                  <Link
                    href={`/movie/${w.movie.movie_id}`}
                    className="truncate text-ink-2 hover:text-ink"
                    title={t("whatif.without", { title: w.movie.title })}
                  >
                    {t("whatif.without", { title: w.movie.title })}
                  </Link>
                  <span className="h-2 overflow-hidden rounded-full bg-white/10" aria-hidden>
                    <span
                      className={`block h-full rounded-full ${drop > 0 ? "bg-accent" : "bg-white/40"}`}
                      style={{ width: `${Math.max(4, (Math.max(drop, 0) / widest) * 100)}%` }}
                    />
                  </span>
                  <span className={`text-right tabular-nums ${drop > 0 ? "text-ink" : "text-muted"}`}>
                    {rankText(w.rank)}
                  </span>
                </li>
              );
            })}
          </ul>
          <p className="mt-3 text-xs leading-5 text-muted">{t("whatif.note")}</p>
        </>
      ) : null}
    </section>
  );
}

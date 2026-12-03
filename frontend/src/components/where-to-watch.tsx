"use client";

import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { ExternalLink, Globe, Play } from "lucide-react";
import { useMemo, useSyncExternalStore } from "react";
import { api } from "@/lib/api";
import { useI18n, type Key } from "@/lib/i18n";
import { ago } from "@/lib/time";
import type { WatchInfo, WatchOffer } from "@/lib/types";

// The country whose services are shown: India first, the viewer's choice remembered in this browser.
const DEFAULT_REGION = "IN";
const COUNTRIES = ["IN", "US", "GB", "CA", "AU", "AE", "SG", "MY", "NZ", "DE", "FR", "JP"];
const REGION_KEY = "redbox.region";
let region: string | null = null;
const listeners = new Set<() => void>();

function readRegion(): string {
  if (region === null) {
    try {
      const saved = localStorage.getItem(REGION_KEY);
      region = saved && COUNTRIES.includes(saved) ? saved : DEFAULT_REGION;
    } catch {
      region = DEFAULT_REGION; // storage blocked
    }
  }
  return region;
}

function chooseRegion(next: string) {
  region = next;
  try {
    localStorage.setItem(REGION_KEY, next);
  } catch {
    // storage blocked: the choice lasts for this page
  }
  listeners.forEach((l) => l());
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

const GROUPS: { kinds: WatchOffer["kind"][]; label: Key }[] = [
  { kinds: ["stream"], label: "watch.stream" },
  { kinds: ["free"], label: "watch.free" },
  { kinds: ["ads"], label: "watch.ads" },
  { kinds: ["rent"], label: "watch.rent" },
  { kinds: ["buy"], label: "watch.buy" },
  { kinds: ["page"], label: "watch.pages" },
];

/** Where to watch the film: the services that stream, rent or sell it in the chosen country (JustWatch's
 *  data via TMDB, when the API has a key), else the film's pages on services (Wikidata), each a link that
 *  opens the service. Always ends with every option for the country and the trailer. */
export function WhereToWatch({ movieId, title, year }: { movieId: number; title: string; year: number | null }) {
  const { t, lang } = useI18n();
  const where = useSyncExternalStore(subscribe, readRegion, () => DEFAULT_REGION);
  const names = useMemo(() => new Intl.DisplayNames([lang, "en"], { type: "region" }), [lang]);
  const country = names.of(where) ?? where;
  const info = useQuery({
    queryKey: ["watch", movieId, where],
    queryFn: () => api<WatchInfo>(`/movies/${movieId}/watch`, { query: { region: where } }),
    staleTime: 60 * 60 * 1000,
    placeholderData: keepPreviousData, // the last country's answer stays while the next one loads
    retry: 1,
  });
  const data = info.data;
  // if the API can't be reached, the two search links still work
  const more = data?.more_url ?? `https://www.justwatch.com/${where === "GB" ? "uk" : where.toLowerCase()}/search?q=${encodeURIComponent(title)}`;
  const site = more.includes("themoviedb.org") ? "TMDB" : "JustWatch";
  const trailer =
    data?.trailer_url ??
    `https://www.youtube.com/results?search_query=${encodeURIComponent(`${title} ${year ?? ""} official trailer`.trim())}`;

  return (
    <section
      aria-labelledby="watch-title"
      aria-busy={info.isFetching}
      className="mt-6 max-w-2xl rounded bg-black/50 px-4 py-4"
      data-testid="where-to-watch"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 id="watch-title" className="text-[13px] font-semibold text-accent-text">
          {t("watch.title")}
        </h2>
        <label className="flex items-center gap-2 text-xs text-muted">
          <Globe size={14} strokeWidth={1.5} aria-hidden />
          <span className="sr-only">{t("watch.country")}</span>
          <select
            value={where}
            onChange={(e) => chooseRegion(e.target.value)}
            className="h-8 rounded border border-line-strong bg-black/40 px-2 text-[13px] text-ink focus:border-ink focus:outline-none"
          >
            {COUNTRIES.map((c) => (
              <option key={c} value={c}>
                {names.of(c) ?? c}
              </option>
            ))}
          </select>
        </label>
      </div>

      <div className={`transition-opacity duration-200 ${info.isPlaceholderData ? "opacity-60" : ""}`}>
        {!data ? (
          info.isError ? null : (
            <p className="mt-3 text-[13px] text-muted">{t("watch.loading")}</p>
          )
        ) : data.source === "justwatch" && !data.offers.length ? (
          <p className="mt-3 text-[13px] text-ink-2">{t("watch.none", { country })}</p>
        ) : (
          <dl className="mt-3 space-y-3">
            {GROUPS.map(({ kinds, label }) => {
              const offers = data.offers.filter((o) => kinds.includes(o.kind));
              if (!offers.length) return null;
              return (
                <div key={label} className="grid gap-2 sm:grid-cols-[96px_minmax(0,1fr)] sm:items-start">
                  <dt className="pt-2 text-xs text-muted">{t(label)}</dt>
                  <dd className="flex flex-wrap gap-2">
                    {offers.map((o) => (
                      <ServiceLink key={`${o.kind}-${o.service}`} offer={o} site={site} />
                    ))}
                  </dd>
                </div>
              );
            })}
          </dl>
        )}
        {data?.source === "wikidata" ? (
          <p className="mt-3 text-xs leading-5 text-muted">{t("watch.pagesNote", { country })}</p>
        ) : null}
      </div>

      <div className="mt-4 flex flex-wrap items-center gap-x-5 gap-y-2 text-[13px]">
        <a href={more} target="_blank" rel="noopener noreferrer" className="inline-flex items-center gap-1 text-ink underline-offset-4 hover:underline">
          {t("watch.more", { site })} <ExternalLink size={13} strokeWidth={1.5} aria-hidden />
        </a>
        <a href={trailer} target="_blank" rel="noopener noreferrer" className="inline-flex items-center gap-1 text-ink-2 underline-offset-4 hover:text-ink hover:underline">
          <Play size={13} strokeWidth={1.5} aria-hidden /> {t("watch.trailer")}
        </a>
      </div>
      {data?.source === "justwatch" ? (
        <p className="mt-3 text-xs text-muted">
          {t("watch.source")}
          {data.checked_at ? ` · ${t("watch.checked", { when: ago(data.checked_at, lang) })}` : ""}
        </p>
      ) : null}
    </section>
  );
}

function ServiceLink({ offer, site }: { offer: WatchOffer; site: string }) {
  const { t } = useI18n();
  return (
    <a
      href={offer.url}
      target="_blank"
      rel="noopener noreferrer"
      title={offer.direct ? t("watch.opens", { service: offer.service }) : t("watch.more", { site })}
      className="inline-flex h-9 items-center gap-2 rounded border border-line-strong bg-black/30 px-3 text-[13px] text-ink transition-colors duration-200 hover:border-ink-2 hover:bg-white/5"
    >
      {offer.logo ? (
        // eslint-disable-next-line @next/next/no-img-element -- TMDB's 92 px service logos, already small
        <img src={offer.logo} alt="" width={20} height={20} className="size-5 rounded-[4px]" />
      ) : null}
      {offer.service}
      <ExternalLink size={13} strokeWidth={1.5} className="text-muted" aria-hidden />
    </a>
  );
}

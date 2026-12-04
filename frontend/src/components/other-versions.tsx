"use client";

import { useQuery } from "@tanstack/react-query";
import { ExternalLink } from "lucide-react";
import Link from "next/link";
import { api } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import type { VersionsOut } from "@/lib/types";

const chip =
  "inline-flex min-h-8 items-center gap-2 rounded border border-line-strong bg-black/30 px-3 py-1 text-[13px] text-ink transition-colors duration-200 hover:border-ink-2";

/** The same story in other languages: remakes of this film and the film it remakes (Wikidata's "based on"
 *  and "derivative work", plus remakes Wikipedia's summaries name). A version Red Box has opens its page;
 *  any other opens its Wikipedia article. Hidden when the film has none. */
export function OtherVersions({ movieId }: { movieId: number }) {
  const { t, genre } = useI18n();
  const versions = useQuery({
    queryKey: ["versions", movieId],
    queryFn: () => api<VersionsOut>(`/movies/${movieId}/versions`),
    staleTime: 3_600_000,
    retry: false,
  });
  const list = versions.data?.versions ?? [];
  if (!list.length) return null;
  return (
    <section aria-labelledby="versions-title" className="mt-8">
      <h2 id="versions-title" className="text-[13px] text-muted">
        {t("versions.title")} <span className="text-muted">· {t("versions.sub")}</span>
      </h2>
      <ul className="mt-2 flex flex-wrap gap-2">
        {list.map((v) => {
          const meta = [v.language ? genre(v.language) : null, v.year].filter(Boolean).join(" · ");
          const body = (
            <>
              <span className="font-medium">{v.title}</span>
              {meta ? <span className="text-muted">{meta}</span> : null}
            </>
          );
          return (
            <li key={`${v.title}-${v.year}-${v.language}`}>
              {v.movie_id ? (
                <Link href={`/movie/${v.movie_id}`} className={chip}>
                  {body}
                </Link>
              ) : v.url ? (
                <a href={v.url} target="_blank" rel="noreferrer" className={chip} title={t("versions.wiki")}>
                  {body}
                  <ExternalLink size={14} strokeWidth={1.5} className="text-muted" aria-label={t("versions.wiki")} />
                </a>
              ) : (
                <span className={chip}>{body}</span>
              )}
            </li>
          );
        })}
      </ul>
    </section>
  );
}

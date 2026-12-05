"use client";

import { useQuery } from "@tanstack/react-query";
import { Languages } from "lucide-react";
import { useState } from "react";
import { api } from "@/lib/api";
import { useProfile, useSetLanguages } from "@/lib/hooks";
import { useI18n } from "@/lib/i18n";
import type { LanguageCount } from "@/lib/types";
import { Chip } from "./ui";

/** The languages a viewer's films are in: every list (top picks, rows, new releases, films to rate)
 *  keeps to the ones chosen here, saved on their profile. None chosen: all languages. */
export function FilmLanguages() {
  const { t, genre } = useI18n();
  const profile = useProfile();
  const save = useSetLanguages();
  const [open, setOpen] = useState(false);
  const all = useLanguageList();
  const chosen = save.isPending ? save.variables : (profile.data?.languages ?? []);
  if (!profile.data) return null;
  const toggle = (language: string) =>
    save.mutate(chosen.includes(language) ? chosen.filter((x) => x !== language) : [...chosen, language]);
  return (
    <section aria-label={t("langs.label")} aria-busy={save.isPending} className="mb-8">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2 text-sm">
        <Languages size={16} strokeWidth={1.5} className="text-muted" aria-hidden />
        <span className="text-ink-2">{t("langs.label")}</span>
        <span data-testid="film-languages" className="font-medium">
          {chosen.length ? chosen.map(genre).join(", ") : t("langs.all")}
        </span>
        <button
          type="button"
          aria-expanded={open}
          onClick={() => setOpen((o) => !o)}
          className="h-8 rounded border border-line-strong px-3 text-[13px] font-medium text-ink-2 transition-colors duration-200 hover:border-ink-2 hover:text-ink focus-visible:outline-2 focus-visible:outline-ink"
        >
          {open ? t("langs.done") : t("langs.change")}
        </button>
      </div>
      {open ? (
        <div className="mt-4">
          <p className="mb-3 text-xs text-muted">{t("langs.help")}</p>
          <LanguageChips all={all.data ?? []} chosen={chosen} toggle={toggle} clear={() => save.mutate([])} />
        </div>
      ) : null}
    </section>
  );
}

/** The languages the app has films in (30 or more), most films first. */
export function useLanguageList() {
  return useQuery({
    queryKey: ["film-language-list"],
    queryFn: () => api<LanguageCount[]>("/bridge/languages"),
    staleTime: 60 * 60 * 1000,
  });
}

export function LanguageChips({
  all,
  chosen,
  toggle,
  clear,
}: {
  all: LanguageCount[];
  chosen: string[];
  toggle: (language: string) => void;
  clear: () => void;
}) {
  const { t, genre } = useI18n();
  return (
    <div className="flex flex-wrap gap-2">
      <Chip selected={!chosen.length} onClick={clear}>
        {t("langs.all")}
      </Chip>
      {all.map(({ language }) => (
        <Chip key={language} selected={chosen.includes(language)} onClick={() => toggle(language)}>
          {genre(language)}
        </Chip>
      ))}
    </div>
  );
}

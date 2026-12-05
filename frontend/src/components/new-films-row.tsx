"use client";

import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { api } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import { ago } from "@/lib/time";
import type { Recommendation } from "@/lib/types";
import { LanguagePicker } from "./language-picker";
import { MovieRow } from "./movie-row";

type NewFilms = {
  languages: string[];
  language: string | null;
  refreshed_at: string | null;
  items: Recommendation[];
};
const ALL = "all";

/** New releases: films of the last three years that the models' data does not have, in every language the
 *  API follows (it looks for more every day). Ranked for this user from each film's story and from what
 *  Red Box viewers think of it; a brand-new user gets the most talked-about ones in the genres they picked.
 *  Rating one here teaches the row (and every viewer like you). All languages, or one picked with the
 *  filter: the six main ones as buttons, the rest under "More languages". Hidden when the API has none. */
export function NewFilmsRow({ userId, newUser = false }: { userId: string; newUser?: boolean }) {
  const { t, genre, lang } = useI18n();
  const [language, setLanguage] = useState(ALL);
  const films = useQuery({
    queryKey: ["new-films", userId, language],
    queryFn: () =>
      api<NewFilms>("/recommendations/new-films", {
        query: language === ALL ? { k: 20 } : { k: 20, language },
      }),
    placeholderData: keepPreviousData, // the current films stay while another language loads
    retry: false,
  });
  const data = films.data;
  if (!data?.languages.length || (language === ALL && !data.items.length)) return null;
  const filter =
    data.languages.length > 1 ? (
      <LanguagePicker
        label={t("row.newFilmsLanguage")}
        value={language}
        options={[
          { value: ALL, label: t("row.newFilmsEveryLanguage") },
          ...data.languages.map((l) => ({ value: l, label: genre(l) })),
        ]}
        onChange={setLanguage}
        shown={7}
      />
    ) : null;
  // with a single language the row is simply that language's
  const shown = language === ALL && data.languages.length === 1 ? data.languages[0] : language;
  const about = newUser ? t("row.newFilmsSubNew") : t("row.newFilmsSub");
  const checked = data.refreshed_at ? t("row.newFilmsChecked", { when: ago(data.refreshed_at, lang) }) : null;
  return (
    <div
      aria-busy={films.isPlaceholderData}
      className={`transition-opacity duration-200 ${films.isPlaceholderData ? "opacity-60" : ""}`}
    >
      <MovieRow
        title={shown === ALL ? t("row.newFilmsAll") : t("row.newFilms", { language: genre(shown) })}
        subtitle={checked ? `${about} · ${checked}` : about}
        items={data.items}
        source="new_films"
        action={filter}
        rateable
      />
    </div>
  );
}

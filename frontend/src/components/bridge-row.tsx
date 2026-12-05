"use client";

import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { api } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import type { BridgeOut } from "@/lib/types";
import { LanguagePicker } from "./language-picker";
import { MovieRow } from "./movie-row";

/** Your taste, in another language. Every model places films of every language in one taste space, so a
 *  viewer's history points at the films they would like in a language they rarely watch: the versions of
 *  films they liked first ("the Tamil version of Drishyam"), then that language's films nearest their
 *  taste. The API picks the biggest language the viewer rarely watches; the picker changes it (the viewer's
 *  own languages too, for the films the models were not trained on). Hidden when there is nothing to
 *  bridge to. */
export function BridgeRow({ userId }: { userId: string }) {
  const { t, genre } = useI18n();
  const [language, setLanguage] = useState<string | null>(null);
  const bridge = useQuery({
    queryKey: ["bridge", userId, language],
    queryFn: () => api<BridgeOut>("/recommendations/bridge", { query: { k: 20, language } }),
    placeholderData: keepPreviousData,
    retry: false,
  });
  const data = bridge.data;
  if (!data?.language || !data.items.length) return null;
  // most films first: the biggest languages as buttons, the rest under "More languages"
  const options = data.languages.map((l) => l.language).filter((l) => l !== "English");
  if (!options.includes(data.language)) options.push(data.language);
  return (
    <div
      aria-busy={bridge.isPlaceholderData}
      className={`transition-opacity duration-200 ${bridge.isPlaceholderData ? "opacity-60" : ""}`}
    >
      <MovieRow
        title={t("bridge.title", { language: genre(data.language) })}
        subtitle={t("bridge.sub")}
        items={data.items}
        source="bridge"
        action={
          options.length > 1 ? (
            <LanguagePicker
              label={t("bridge.language")}
              value={data.language}
              options={options.map((l) => ({ value: l, label: genre(l) }))}
              onChange={setLanguage}
            />
          ) : null
        }
        rateable
      />
    </div>
  );
}

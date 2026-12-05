"use client";

import { useI18n } from "@/lib/i18n";
import { Segmented } from "./ui";

/** A language filter that stays one line however many languages there are: the first ``shown`` options
 *  as buttons, the rest in a "More languages" menu (a language chosen there shows as selected). */
export function LanguagePicker({
  label,
  value,
  options,
  onChange,
  shown = 6,
}: {
  label: string;
  value: string;
  options: { value: string; label: string }[];
  onChange: (v: string) => void;
  shown?: number;
}) {
  const { t } = useI18n();
  if (options.length <= shown + 1) {
    return <Segmented label={label} value={value} options={options} onChange={onChange} />;
  }
  const head = options.slice(0, shown);
  const rest = options.slice(shown);
  const inRest = rest.some((o) => o.value === value);
  return (
    <div className="flex max-w-full flex-wrap items-center gap-2">
      <Segmented label={label} value={inRest ? "" : value} options={head} onChange={onChange} />
      <select
        aria-label={`${label}: ${t("lang.more")}`}
        value={inRest ? value : ""}
        onChange={(e) => e.target.value && onChange(e.target.value)}
        className={`h-10 rounded px-3 text-[13px] font-medium transition-colors duration-200 focus-visible:outline-2 focus-visible:outline-ink ${
          inRest ? "bg-ink text-black" : "bg-surface text-ink-2 hover:text-ink"
        }`}
      >
        <option value="">{t("lang.more")}</option>
        {rest.map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
    </div>
  );
}

"use client";

import { ChevronRight } from "lucide-react";
import Link from "next/link";
import { PageHeader } from "@/components/ui";
import { useI18n } from "@/lib/i18n";
import { HELP, type Section } from "./content";

/** How to use Red Box, in the interface language: open to everyone, signed in or not. */
export function HelpView() {
  const { lang } = useI18n();
  const help = HELP[lang];
  return (
    <div className="pb-16">
      <PageHeader title={help.title}>
        <p>{help.intro}</p>
      </PageHeader>
      <div className="grid gap-10 lg:grid-cols-[220px_minmax(0,1fr)]">
        <nav aria-label={help.contents} className="h-fit lg:sticky lg:top-24">
          <h2 className="text-[13px] font-medium text-muted">{help.contents}</h2>
          <ol className="mt-3 flex flex-wrap gap-x-4 gap-y-2 text-[13px] lg:flex-col lg:gap-1">
            {help.sections.map((s) => (
              <li key={s.id}>
                <a href={`#${s.id}`} className="text-ink-2 underline-offset-4 hover:text-ink hover:underline">
                  {s.title}
                </a>
              </li>
            ))}
          </ol>
        </nav>
        <div className="max-w-[44rem] space-y-12" data-testid="help">
          {help.sections.map((s) => (
            <HelpSection key={s.id} section={s} />
          ))}
        </div>
      </div>
    </div>
  );
}

function HelpSection({ section: s }: { section: Section }) {
  return (
    <section id={s.id} aria-labelledby={`${s.id}-title`} className="scroll-mt-24">
      <h2 id={`${s.id}-title`} className="text-xl font-semibold leading-8 sm:text-2xl">
        {s.title}
      </h2>
      {s.steps ? (
        <ol className="mt-4 space-y-3">
          {s.steps.map((step, i) => (
            <li key={i} className="flex gap-4 text-base leading-7 text-ink-2">
              <span aria-hidden className="w-5 shrink-0 text-right font-medium tabular-nums text-accent-text">
                {i + 1}
              </span>
              <span>{step}</span>
            </li>
          ))}
        </ol>
      ) : null}
      {s.items ? (
        <dl className="mt-4 divide-y divide-line border-y border-line">
          {s.items.map(([name, what]) => (
            <div key={name} className="grid gap-1 py-3 sm:grid-cols-[200px_minmax(0,1fr)] sm:gap-6">
              <dt className="text-base font-medium text-ink">{name}</dt>
              <dd className="text-base leading-7 text-ink-2">{what}</dd>
            </div>
          ))}
        </dl>
      ) : null}
      {s.body?.map((p, i) => (
        <p key={i} className="mt-4 text-base leading-7 text-ink-2">
          {p}
        </p>
      ))}
      {s.link ? (
        <Link
          href={s.link.href}
          className="mt-4 inline-flex items-center gap-1 text-base font-medium text-ink underline-offset-4 hover:underline"
        >
          {s.link.label} <ChevronRight aria-hidden size={18} strokeWidth={1.5} />
        </Link>
      ) : null}
    </section>
  );
}

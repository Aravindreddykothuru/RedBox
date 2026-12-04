import type { Metadata } from "next";
import { Suspense } from "react";
import { Skeleton } from "@/components/ui";
import { TuneView } from "./tune-view";

export const metadata: Metadata = { title: "Tune my picks" };

export default function TunePage() {
  return (
    <Suspense fallback={<Skeleton className="mt-10 h-96 w-full" />}>
      <TuneView />
    </Suspense>
  );
}

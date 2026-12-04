import type { Metadata } from "next";
import { Suspense } from "react";
import { Skeleton } from "@/components/ui";
import { PrivateView } from "./private-view";

export const metadata: Metadata = { title: "Private mode" };

export default function PrivatePage() {
  return (
    <Suspense fallback={<Skeleton className="mt-10 h-96 w-full" />}>
      <PrivateView />
    </Suspense>
  );
}

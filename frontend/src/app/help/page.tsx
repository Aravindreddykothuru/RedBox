import type { Metadata } from "next";
import { HelpView } from "./help-view";

export const metadata: Metadata = {
  title: "How it works",
  description: "How to use Red Box: get started, rate films, choose your film languages, and how the picks are made",
};

export default function HelpPage() {
  return <HelpView />;
}

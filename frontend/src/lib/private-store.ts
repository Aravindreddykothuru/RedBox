"use client";

import { useSyncExternalStore } from "react";

// Private mode's state, on this device only: the films you like and whether posters load. Kept in
// localStorage and never sent anywhere (see lib/private-model.ts).
export type PrivateState = { liked: number[]; posters: boolean };

const KEY = "redbox.private";
const EMPTY: PrivateState = { liked: [], posters: false };
let state: PrivateState | null = null;
const listeners = new Set<() => void>();

function read(): PrivateState {
  if (state === null) {
    state = EMPTY;
    try {
      const raw = JSON.parse(localStorage.getItem(KEY) ?? "null");
      if (raw && Array.isArray(raw.liked)) {
        state = { liked: raw.liked.filter((x: unknown) => Number.isInteger(x)), posters: raw.posters === true };
      }
    } catch {
      // storage blocked or unreadable: start empty
    }
  }
  return state;
}

export function setPrivateState(update: (s: PrivateState) => PrivateState) {
  state = update(read());
  try {
    if (state.liked.length || state.posters) localStorage.setItem(KEY, JSON.stringify(state));
    else localStorage.removeItem(KEY);
  } catch {
    // storage blocked: the state lasts for this page
  }
  listeners.forEach((l) => l());
}

function subscribe(l: () => void) {
  listeners.add(l);
  return () => listeners.delete(l);
}

export function usePrivateState(): PrivateState {
  return useSyncExternalStore(subscribe, read, () => EMPTY);
}

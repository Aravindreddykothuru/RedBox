// Private mode: recommendations computed in the browser. The page downloads the iALS model once (every
// film's factors and the fold-in's Gram matrix; GET /private/model.json and /private/factors.bin, public
// and cached) and never sends the films you like anywhere. The fold-in is the server's own
// (recsys/serving/beyond.py private_model): u = (G + a Q_h'Q_h)^-1 (1 + a) sum(Q_h), then every film's score
// is Q u. G is Q'Q + reg I over the models' films; a is iALS's confidence weight.

import { API_URL } from "./config";
import type { PrivateFilm, PrivateModel } from "./types";

export type LoadedModel = PrivateModel & { factors: Float32Array; row: Map<number, number> };

/** Downloads the model without any identity: no session header, no cookies. */
export async function loadPrivateModel(signal?: AbortSignal): Promise<LoadedModel> {
  const opts: RequestInit = { credentials: "omit", signal };
  const [meta, blob] = await Promise.all([
    fetch(`${API_URL}/private/model.json`, opts).then((r) => {
      if (!r.ok) throw new Error(`model.json: ${r.status}`);
      return r.json() as Promise<PrivateModel>;
    }),
    fetch(`${API_URL}/private/factors.bin`, opts).then((r) => {
      if (!r.ok) throw new Error(`factors.bin: ${r.status}`);
      return r.arrayBuffer();
    }),
  ]);
  const factors = littleEndianFloats(blob);
  if (factors.length !== meta.films.length * meta.dim) throw new Error("the model's files do not match");
  return { ...meta, factors, row: new Map(meta.films.map((f, i) => [f[0], i])) };
}

function littleEndianFloats(buffer: ArrayBuffer): Float32Array {
  const littleEndian = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;
  if (littleEndian) return new Float32Array(buffer);
  const view = new DataView(buffer);
  const out = new Float32Array(buffer.byteLength / 4);
  for (let i = 0; i < out.length; i++) out[i] = view.getFloat32(i * 4, true);
  return out;
}

/** The viewer's taste vector from the films they like (those the model was trained on). */
export function foldIn(model: LoadedModel, likedIds: number[]): Float64Array | null {
  const { dim, alpha, gram, factors, n_model } = model;
  const rows = likedIds.map((id) => model.row.get(id)).filter((r): r is number => r !== undefined && r < n_model);
  if (!rows.length) return null;
  const a = Float64Array.from(gram);
  const b = new Float64Array(dim);
  for (const r of rows) {
    const q = factors.subarray(r * dim, (r + 1) * dim);
    for (let i = 0; i < dim; i++) {
      b[i] += (1 + alpha) * q[i];
      const qi = alpha * q[i];
      for (let j = 0; j < dim; j++) a[i * dim + j] += qi * q[j];
    }
  }
  return solveSpd(a, b, dim);
}

/** Solves A x = b for a symmetric positive definite A (Cholesky), in place. */
export function solveSpd(a: Float64Array, b: Float64Array, n: number): Float64Array {
  for (let j = 0; j < n; j++) {
    let d = a[j * n + j];
    for (let k = 0; k < j; k++) d -= a[j * n + k] * a[j * n + k];
    if (d <= 0) throw new Error("the fold-in matrix is not positive definite");
    const l = Math.sqrt(d);
    a[j * n + j] = l;
    for (let i = j + 1; i < n; i++) {
      let s = a[i * n + j];
      for (let k = 0; k < j; k++) s -= a[i * n + k] * a[j * n + k];
      a[i * n + j] = s / l;
    }
  }
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = b[i];
    for (let k = 0; k < i; k++) s -= a[i * n + k] * y[k];
    y[i] = s / a[i * n + i];
  }
  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let s = y[i];
    for (let k = i + 1; k < n; k++) s -= a[k * n + i] * x[k];
    x[i] = s / a[i * n + i];
  }
  return x;
}

/** The k best films for a taste vector, leaving out the ones already liked. */
export function topFilms(model: LoadedModel, taste: Float64Array, exclude: Set<number>, k: number): PrivateFilm[] {
  const { dim, factors, films } = model;
  const best: { i: number; s: number }[] = [];
  for (let i = 0; i < films.length; i++) {
    if (exclude.has(films[i][0])) continue;
    let s = 0;
    for (let d = 0; d < dim; d++) s += factors[i * dim + d] * taste[d];
    if (best.length < k) {
      best.push({ i, s });
      if (best.length === k) best.sort((x, y) => y.s - x.s);
    } else if (s > best[k - 1].s) {
      let at = k - 1;
      while (at > 0 && best[at - 1].s < s) at--;
      best.splice(at, 0, { i, s });
      best.pop();
    }
  }
  return best.sort((x, y) => y.s - x.s).map((x) => films[x.i]);
}

/** Title search over the downloaded films: every word must appear; the most watched first. */
export function searchFilms(model: LoadedModel, query: string, k = 8): PrivateFilm[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return [];
  const out: PrivateFilm[] = [];
  for (const f of model.films) {
    const title = f[1].toLowerCase();
    if (words.every((w) => title.includes(w))) out.push(f);
  }
  return out.sort((x, y) => y[5] - x[5]).slice(0, k);
}

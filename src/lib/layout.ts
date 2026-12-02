import { UMAP } from 'umap-js';
import { pca2 } from './pca.ts';

/** Seeded PRNG so the same words always give the same map. */
function mulberry32(seed: number): () => number {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** 2D layout that keeps neighbours together (UMAP, cosine distance). Falls back to PCA for tiny sets. */
export function layout2d(vectors: ArrayLike<number>[]): [number, number][] {
  if (vectors.length < 12) {
    const proj = pca2(vectors);
    return vectors.map((v) => proj.project(v));
  }
  const data = vectors.map((v) => Array.from(v));
  const umap = new UMAP({
    nComponents: 2,
    nNeighbors: 8,
    minDist: 0.9,
    spread: 1.5,
    random: mulberry32(42),
    distanceFn: (a, b) => 1 - a.reduce((s, x, i) => s + x * b[i], 0),
  });
  return umap.fit(data).map(([x, y]) => [x, y]);
}

export interface Label {
  dx: number;
  dy: number;
  anchor: 'start' | 'middle' | 'end';
}

type Box = [number, number, number, number];

const overlap = (a: Box, b: Box) =>
  Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));

/**
 * Greedy label placement: crowded points choose first, each takes the nearest of 24 spots that
 * overlaps other labels and dots the least, then more passes move the labels that still collide.
 */
export function placeLabels(
  points: { x: number; y: number; text: string; size?: number; bold?: boolean }[],
  bounds: { width: number; height: number },
): Label[] {
  const spots = (s: number): Label[] =>
    [1, 1.9, 2.8].flatMap((k) => [
      { dx: 10 * k, dy: s * 0.35, anchor: 'start' as const },
      { dx: -10 * k, dy: s * 0.35, anchor: 'end' as const },
      { dx: 0, dy: -9 * k, anchor: 'middle' as const },
      { dx: 0, dy: s * 0.8 + 9 * k, anchor: 'middle' as const },
      { dx: 6 * k, dy: -7 * k, anchor: 'start' as const },
      { dx: -6 * k, dy: -7 * k, anchor: 'end' as const },
      { dx: 6 * k, dy: s * 0.8 + 6 * k, anchor: 'start' as const },
      { dx: -6 * k, dy: s * 0.8 + 6 * k, anchor: 'end' as const },
    ]);
  const boxOf = (p: (typeof points)[number], l: Label): Box => {
    const s = p.size ?? 15;
    const w = p.text.length * s * (p.bold ? 0.62 : 0.55);
    const left = l.anchor === 'start' ? p.x + l.dx : l.anchor === 'end' ? p.x + l.dx - w : p.x + l.dx - w / 2;
    // A few units of padding keep neighbouring labels from touching.
    return [left - 3, p.y + l.dy - s * 0.85, left + w + 3, p.y + l.dy + s * 0.3];
  };
  const dots: Box[] = points.map((p) => [p.x - 9, p.y - 9, p.x + 9, p.y + 9]);
  const placed: (Box | null)[] = points.map(() => null);
  const labels: Label[] = points.map(() => spots(15)[0]);
  const place = (i: number) => {
    const p = points[i];
    let best = { cost: Infinity, label: labels[i], box: [0, 0, 0, 0] as Box };
    spots(p.size ?? 15).forEach((label, rank) => {
      const box = boxOf(p, label);
      const outside = box[0] < 0 || box[2] > bounds.width || box[1] < 0 || box[3] > bounds.height;
      let cost = (outside ? 1e6 : 0) + rank * 0.5;
      placed.forEach((b, j) => {
        if (b && j !== i) cost += 3 * overlap(box, b);
      });
      dots.forEach((d, j) => {
        if (j !== i) cost += 4 * overlap(box, d);
      });
      if (cost < best.cost) best = { cost, label, box };
    });
    labels[i] = best.label;
    placed[i] = best.box;
    return best.cost;
  };
  const crowd = points.map((p) => points.filter((q) => Math.hypot(q.x - p.x, q.y - p.y) < 70).length);
  const order = points.map((_, i) => i).sort((a, b) => crowd[b] - crowd[a]);
  const costs = new Map(order.map((i) => [i, place(i)]));
  for (let pass = 0; pass < 4; pass++) {
    for (const i of order) if (costs.get(i)! >= 1) costs.set(i, place(i));
  }
  return labels;
}

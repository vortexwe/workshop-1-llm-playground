export interface Distribution {
  /** Probabilities after temperature and top-p, summing to 1 over kept tokens. */
  probs: Float32Array;
  /** Probabilities at temperature 1 with no filtering. */
  raw: Float32Array;
  /** Number of tokens that survive the top-p cut. */
  kept: number;
}

export function softmax(logits: ArrayLike<number>, temperature = 1): Float32Array {
  const n = logits.length;
  const out = new Float32Array(n);
  if (temperature <= 0) {
    out[argmax(logits)] = 1;
    return out;
  }
  let max = -Infinity;
  for (let i = 0; i < n; i++) if (logits[i] > max) max = logits[i];
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp((logits[i] - max) / temperature);
    out[i] = e;
    sum += e;
  }
  for (let i = 0; i < n; i++) out[i] /= sum;
  return out;
}

export function argmax(values: ArrayLike<number>): number {
  let best = 0;
  for (let i = 1; i < values.length; i++) if (values[i] > values[best]) best = i;
  return best;
}

/** Indices of the k largest values, largest first. */
export function topK(values: ArrayLike<number>, k: number): number[] {
  const idx: number[] = [];
  for (let i = 0; i < values.length; i++) {
    if (idx.length < k) {
      idx.push(i);
      if (idx.length === k) idx.sort((a, b) => values[b] - values[a]);
    } else if (values[i] > values[idx[k - 1]]) {
      let j = k - 1;
      while (j > 0 && values[i] > values[idx[j - 1]]) j--;
      idx.splice(j, 0, i);
      idx.pop();
    }
  }
  if (idx.length < k) idx.sort((a, b) => values[b] - values[a]);
  return idx;
}

/** Temperature, then nucleus (top-p) filtering, renormalised. */
export function distribution(logits: ArrayLike<number>, temperature: number, topP: number): Distribution {
  const raw = softmax(logits, 1);
  const probs = softmax(logits, temperature);
  let kept = 1;
  if (topP < 1 && temperature > 0) {
    // Sorting the whole vocabulary is slow; tokens below 1e-7 never decide the nucleus.
    const order: number[] = [];
    for (let i = 0; i < probs.length; i++) if (probs[i] > 1e-7) order.push(i);
    order.sort((a, b) => probs[b] - probs[a]);
    let cumulative = 0;
    kept = 0;
    for (const i of order) {
      if (cumulative >= topP) break;
      cumulative += probs[i];
      kept++;
    }
    if (cumulative >= topP) {
      const keep = new Set(order.slice(0, kept));
      for (let i = 0; i < probs.length; i++) if (!keep.has(i)) probs[i] = 0;
    } else {
      kept = probs.length;
    }
    let sum = 0;
    for (let i = 0; i < probs.length; i++) sum += probs[i];
    for (let i = 0; i < probs.length; i++) probs[i] /= sum;
  } else if (temperature > 0) {
    kept = probs.length;
  }
  return { probs, raw, kept };
}

export function sample(probs: ArrayLike<number>): number {
  let r = Math.random();
  for (let i = 0; i < probs.length; i++) {
    r -= probs[i];
    if (r <= 0) return i;
  }
  return argmax(probs);
}

export interface Projection {
  mean: Float64Array;
  axes: [Float64Array, Float64Array];
  project(v: ArrayLike<number>): [number, number];
}

/** Top-2 principal components by power iteration with deflation. */
export function pca2(vectors: ArrayLike<number>[]): Projection {
  const n = vectors.length;
  const d = vectors[0].length;
  const mean = new Float64Array(d);
  for (const v of vectors) for (let j = 0; j < d; j++) mean[j] += v[j] / n;
  const centered = vectors.map((v) => Float64Array.from({ length: d }, (_, j) => v[j] - mean[j]));

  const axes: Float64Array[] = [];
  for (let c = 0; c < 2; c++) {
    let axis = Float64Array.from({ length: d }, (_, j) => Math.sin(j * 12.9898 + c * 78.233));
    normalize(axis);
    for (let iter = 0; iter < 200; iter++) {
      const next = new Float64Array(d);
      for (const x of centered) {
        const s = dot(x, axis);
        for (let j = 0; j < d; j++) next[j] += s * x[j];
      }
      for (const prev of axes) {
        const s = dot(next, prev);
        for (let j = 0; j < d; j++) next[j] -= s * prev[j];
      }
      normalize(next);
      const delta = 1 - Math.abs(dot(next, axis));
      axis = next;
      if (delta < 1e-9) break;
    }
    axes.push(axis);
  }

  const pair = axes as [Float64Array, Float64Array];
  return {
    mean,
    axes: pair,
    project(v) {
      let x = 0;
      let y = 0;
      for (let j = 0; j < d; j++) {
        const c = v[j] - mean[j];
        x += c * pair[0][j];
        y += c * pair[1][j];
      }
      return [x, y];
    },
  };
}

export function dot(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

export function normalize(v: Float64Array | Float32Array): void {
  const norm = Math.sqrt(dot(v, v)) || 1;
  for (let i = 0; i < v.length; i++) v[i] /= norm;
}

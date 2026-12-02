import { useEffect, useMemo, useState } from 'react';
import { Examples, ModelGate } from '../components/ui.tsx';
import { engine, useModelReady } from '../lib/client.ts';
import { useDebounced } from '../lib/hooks.ts';
import { dot, normalize } from '../lib/pca.ts';
import { layout2d, placeLabels } from '../lib/layout.ts';

const GROUPS: { name: string; words: string[] }[] = [
  { name: 'people', words: ['king', 'queen', 'prince', 'princess', 'man', 'woman', 'boy', 'girl', 'father', 'mother'] },
  { name: 'animals', words: ['dog', 'cat', 'horse', 'lion', 'tiger', 'wolf', 'eagle', 'shark'] },
  { name: 'food', words: ['pizza', 'pasta', 'bread', 'cheese', 'apple', 'banana', 'coffee', 'burger'] },
  { name: 'tech', words: ['python', 'javascript', 'database', 'server', 'laptop', 'keyboard', 'compiler', 'algorithm'] },
  {
    name: 'places',
    words: ['Paris', 'France', 'Rome', 'Italy', 'Berlin', 'Germany', 'Belgrade', 'Serbia', 'Madrid', 'Spain', 'Tokyo', 'Japan'],
  },
  { name: 'feelings', words: ['happy', 'sad', 'angry', 'excited', 'calm', 'afraid'] },
];

// Extra answers the arithmetic can land on, not drawn on the map.
const CANDIDATES = [
  'lady', 'duke', 'emperor', 'throne', 'crown', 'royal', 'daughter', 'son', 'sister', 'brother', 'husband', 'wife',
  'actress', 'nurse', 'London', 'England', 'Vienna', 'Austria', 'Athens', 'Greece', 'Lisbon', 'Portugal', 'Zagreb',
  'Croatia',
];

const ARITHMETIC = [
  { label: 'king − man + woman', a: 'king', b: 'man', c: 'woman' },
  { label: 'brother − man + woman', a: 'brother', b: 'man', c: 'woman' },
  { label: 'Berlin − Germany + Spain', a: 'Berlin', b: 'Germany', c: 'Spain' },
  { label: 'Belgrade − Serbia + Japan', a: 'Belgrade', b: 'Serbia', c: 'Japan' },
];

const PARAMS = [
  { model: 'MiniLM (this map)', vocab: 30522, dim: 384, total: 22.7e6 },
  { model: 'GPT-2 small', vocab: 50257, dim: 768, total: 124e6 },
  { model: 'Qwen2.5 0.5B', vocab: 151936, dim: 896, total: 494e6 },
];

const cache = new Map<string, Float32Array>();

async function embedAll(words: string[]): Promise<void> {
  const missing = [...new Set(words)].filter((w) => !cache.has(w));
  if (missing.length === 0) return;
  const vectors = await engine.embed(missing);
  missing.forEach((w, i) => cache.set(w, vectors[i]));
}

interface Point {
  word: string;
  group: string;
  x: number;
  y: number;
}

const W = 860;
const H = 460;
const PAD = 48;

export function EmbeddingsPanel({ pipelineText }: { pipelineText?: string }) {
  return (
    <ModelGate models={['minilm']} what="This panel">
      <EmbeddingsInner pipelineText={pipelineText} />
    </ModelGate>
  );
}

function EmbeddingsInner({ pipelineText }: { pipelineText?: string }) {
  const pipeline = pipelineText !== undefined;
  const ready = useModelReady('minilm');
  const [ownWords, setOwnWords] = useState('developer, sandwich, Novi Sad');
  const [selected, setSelected] = useState<string | null>('king');
  const [arith, setArith] = useState(ARITHMETIC[0]);
  const [version, setVersion] = useState(0);

  const userWordsRaw = pipeline
    ? [...new Set(pipelineText.match(/[\p{L}\p{N}]+/gu) ?? [])].slice(0, 12).join(',')
    : ownWords;
  const userWordsDebounced = useDebounced(userWordsRaw, 300);
  const userWords = useMemo(
    () =>
      userWordsDebounced
        .split(',')
        .map((w) => w.trim())
        .filter(Boolean)
        .slice(0, 12),
    [userWordsDebounced],
  );
  const background = useMemo(() => GROUPS.flatMap((g) => g.words.map((w) => ({ word: w, group: g.name }))), []);

  useEffect(() => {
    if (!ready) return;
    let live = true;
    embedAll([...background.map((b) => b.word), ...CANDIDATES, ...userWords, arith.a, arith.b, arith.c]).then(
      () => live && setVersion((v) => v + 1),
    );
    return () => {
      live = false;
    };
  }, [ready, background, userWords, arith]);

  const view = useMemo(() => {
    const items = [
      ...background,
      ...userWords.filter((w) => !background.some((b) => b.word === w)).map((w) => ({ word: w, group: 'yours' })),
    ].filter((i) => cache.has(i.word));
    if (items.length < 4) return null;
    const raw = layout2d(items.map((i) => cache.get(i.word)!));
    const points: Point[] = fitToBox(raw, W, H, PAD).map(([x, y], k) => ({ ...items[k], x, y }));
    const labels = placeLabels(
      points.map((p) => ({ x: p.x, y: p.y, text: p.word, size: userWords.includes(p.word) ? 17 : 15, bold: userWords.includes(p.word) })),
      { width: W, height: H },
    );
    return { points, labels };
    // `version` changes when new embeddings land in the module-level cache.
  }, [background, userWords, version]);

  const analogy = useMemo(() => {
    const [va, vb, vc] = [arith.a, arith.b, arith.c].map((w) => cache.get(w));
    if (pipeline || !va || !vb || !vc) return null;
    const vector = Float64Array.from(va, (x, j) => x - vb[j] + vc[j]);
    normalize(vector);
    const pool = [...new Set([...background.map((b) => b.word), ...CANDIDATES, ...userWords])].filter(
      (w) => cache.has(w) && ![arith.a, arith.b, arith.c].includes(w),
    );
    const nearest = pool
      .map((w) => ({ word: w, sim: dot(vector, cache.get(w)!) }))
      .sort((a, b) => b.sim - a.sim)
      .slice(0, 5);
    return { vector, nearest };
  }, [arith, background, userWords, version, pipeline]);

  const neighbours = useMemo(() => {
    const v = selected ? cache.get(selected) : undefined;
    if (!v) return [];
    return [...cache.keys()]
      .filter((w) => w !== selected)
      .map((w) => ({ word: w, sim: dot(v, cache.get(w)!) }))
      .sort((a, b) => b.sim - a.sim)
      .slice(0, 5);
  }, [selected, version]);

  if (!view) return <p className="muted">Embedding the reference words…</p>;

  return (
    <div className="panel-body">
      {!pipeline && (
        <div className="row-controls">
          <label className="field grow">
            <span>Your words, comma separated</span>
            <input value={ownWords} onChange={(e) => setOwnWords(e.target.value)} />
          </label>
        </div>
      )}

      <svg className="embed-map" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Words placed by meaning on a 2D map">
        {view.points.map((p, k) => {
          const l = view.labels[k];
          return (
            <g
              key={p.word}
              className={`pt grp-${p.group}${p.word === selected ? ' is-selected' : ''}${userWords.includes(p.word) ? ' is-mine' : ''}`}
              transform={`translate(${p.x},${p.y})`}
              onClick={() => setSelected(p.word)}
            >
              <circle r={userWords.includes(p.word) ? 7 : 5} />
              <text x={l.dx} y={l.dy} textAnchor={l.anchor}>
                {p.word}
              </text>
            </g>
          );
        })}
      </svg>
      <ul className="legend">
        {GROUPS.map((g) => (
          <li key={g.name} className={`grp-${g.name}`}>
            {g.name}
          </li>
        ))}
        {userWords.length > 0 && <li className="grp-yours">{pipeline ? 'words from your prompt' : 'your words'}</li>}
      </ul>
      <p className="muted small">
        Each word is a vector of 384 numbers. The map squeezes them into 2 dimensions (UMAP), keeping neighbours
        together; distances between far-apart groups mean little. Click a word to see its numbers.
      </p>

      {selected && cache.get(selected) && (
        <section className="subsection">
          <h3>
            “{selected}” as the model sees it: {cache.get(selected)!.length} numbers
          </h3>
          <VectorStrip vector={cache.get(selected)!} />
          {neighbours[0] && (
            <>
              <p className="strip-caption">Closest word: “{neighbours[0].word}”</p>
              <VectorStrip vector={cache.get(neighbours[0].word)!} />
            </>
          )}
          <p className="muted small">
            Nearest by cosine similarity:{' '}
            {neighbours.map((n, i) => (
              <span key={n.word}>
                {i > 0 && ', '}
                {n.word} <span className="num">{n.sim.toFixed(2)}</span>
              </span>
            ))}
          </p>
        </section>
      )}

      {!pipeline && (
        <section className="subsection">
          <h3>Arithmetic with meaning</h3>
          <Examples items={ARITHMETIC} active={arith.label} onPick={setArith} />
          {analogy && (
            <div className="analogy">
              <AnalogyPlot a={arith.a} b={arith.b} c={arith.c} result={analogy.vector} nearest={analogy.nearest.slice(0, 3).map((n) => n.word)} />
              <ol className="nearest">
                {analogy.nearest.map((n, i) => (
                  <li key={n.word} className={i === 0 ? 'is-top' : ''}>
                    <span className="nearest-word">{n.word}</span>
                    <span className="bar-track">
                      <span className="bar-fill" style={{ width: `${Math.max(0, n.sim) * 100}%` }} />
                    </span>
                    <span className="num">{n.sim.toFixed(2)}</span>
                  </li>
                ))}
              </ol>
            </div>
          )}
          <p className="muted small">
            The diamond is {arith.a} − {arith.b} + {arith.c}. The closer a word sits to it, the more similar it is (rings
            at 0.6, 0.4, 0.2 and 0). {arith.a} and {arith.c} are close because they are part of the sum; the nearest
            other word is the answer. Similarity 1.00 would be identical.
          </p>
        </section>
      )}

      {!pipeline && (
        <section className="subsection">
          <h3>Where parameters come from</h3>
          <table className="compare params">
            <thead>
              <tr>
                <th>Model</th>
                <th>Vocabulary × numbers per token</th>
                <th>Embedding table</th>
                <th>Whole model</th>
              </tr>
            </thead>
            <tbody>
              {PARAMS.map((p) => (
                <tr key={p.model}>
                  <th>{p.model}</th>
                  <td className="num">
                    {p.vocab.toLocaleString('en-US')} × {p.dim}
                  </td>
                  <td className="num">{((p.vocab * p.dim) / 1e6).toFixed(1)}M</td>
                  <td className="num">{(p.total / 1e6).toFixed(0)}M</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted small">
            A parameter is one learned number. A 70B model has 70,000,000,000 of them; at 2 bytes each that is 140 GB
            before it answers anything.
          </p>
        </section>
      )}
    </div>
  );
}

function fitToBox(raw: [number, number][], w: number, h: number, pad: number): [number, number][] {
  const xs = raw.map((p) => p[0]);
  const ys = raw.map((p) => p[1]);
  const [minX, maxX, minY, maxY] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  return raw.map(([x, y]) => [
    pad + ((x - minX) / (maxX - minX || 1)) * (w - 2 * pad),
    h - pad - ((y - minY) / (maxY - minY || 1)) * (h - 2 * pad),
  ]);
}

const AW = 520;
const AH = 380;
const RINGS = [0.6, 0.4, 0.2, 0];

/**
 * Distance from the diamond is 1 − cosine similarity to the result, so “closest” is exact.
 * A 2D projection of 384 dimensions would not keep that, and the answer could land far away.
 */
function AnalogyPlot({ a, b, c, result, nearest }: { a: string; b: string; c: string; result: Float64Array; nearest: string[] }) {
  const cx = AW / 2;
  const cy = 190;
  const scale = 125;
  // Inputs left, right and below, answers across the top; each label points away from the centre.
  const spots: { word: string; deg: number; dx: number; dy: number; anchor: 'start' | 'middle' | 'end' }[] = [
    { word: a, deg: 180, dx: -12, dy: 5, anchor: 'end' },
    { word: c, deg: 0, dx: 12, dy: 5, anchor: 'start' },
    { word: b, deg: 90, dx: 12, dy: 5, anchor: 'start' },
    ...nearest.slice(0, 3).map((word, i) => [
      { word, deg: 270, dx: 0, dy: -14, anchor: 'middle' as const },
      { word, deg: 225, dx: -10, dy: -8, anchor: 'end' as const },
      { word, deg: 315, dx: 10, dy: -8, anchor: 'start' as const },
    ][i]),
  ];
  const points = spots
    .filter((s) => cache.has(s.word))
    .map((s) => {
      const sim = dot(result, cache.get(s.word)!);
      const r = Math.min(1 - sim, 1.3) * scale;
      const t = (s.deg * Math.PI) / 180;
      return { ...s, sim, x: cx + r * Math.cos(t), y: cy + r * Math.sin(t) };
    });
  return (
    <svg className="analogy-plot" viewBox={`0 0 ${AW} ${AH}`} role="img" aria-label={`Words by similarity to ${a} minus ${b} plus ${c}`}>
      {RINGS.map((s) => (
        <g key={s}>
          <circle className="ring" cx={cx} cy={cy} r={(1 - s) * scale} />
          <text className="ring-label" x={cx - 0.707 * (1 - s) * scale + 4} y={cy + 0.707 * (1 - s) * scale + 14}>
            {s}
          </text>
        </g>
      ))}
      {points.map((p) => (
        <g key={p.word} className={`pt ${p.word === nearest[0] ? 'is-answer' : [a, b, c].includes(p.word) ? 'is-input' : 'is-other'}`} transform={`translate(${p.x},${p.y})`}>
          <circle r={6} />
          <text x={p.dx} y={p.dy} textAnchor={p.anchor}>
            {p.word} <tspan className="sim">{p.sim.toFixed(2)}</tspan>
          </text>
        </g>
      ))}
      <g className="pt-result" transform={`translate(${cx},${cy})`}>
        <rect x={-6} y={-6} width={12} height={12} transform="rotate(45)" />
      </g>
    </svg>
  );
}

function VectorStrip({ vector }: { vector: Float32Array }) {
  const max = vector.reduce((m, v) => Math.max(m, Math.abs(v)), 0) || 1;
  const cell = 2;
  return (
    <svg className="strip" viewBox={`0 0 ${vector.length * cell} 24`} preserveAspectRatio="none" aria-hidden="true">
      {Array.from(vector, (v, i) => (
        <rect
          key={i}
          x={i * cell}
          y={0}
          width={cell}
          height={24}
          className={v >= 0 ? 'pos' : 'neg'}
          opacity={Math.abs(v) / max}
        />
      ))}
    </svg>
  );
}

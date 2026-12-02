import { useEffect, useMemo, useRef, useState } from 'react';
import { Examples, ModelGate, Segmented, Toggle } from '../components/ui.tsx';
import { labelTokens, pieceFromToken, visible, type TokenLabel } from '../lib/bytes.ts';
import type { Gpt2Result } from '../lib/engine.ts';
import { useGpt2 } from '../lib/hooks.ts';

// Layers and heads are 1-based, as shown in the UI. Measured on this GPT-2 export: layer 5 head 4
// links pronouns to nouns, 5/12 looks at the previous token, 6/6 copies repeated text.
const EXAMPLES = [
  { label: 'them → keys', text: 'Sarah lost her keys, so she asked John to help her find them.', focus: 'them', layer: 5, head: 4 },
  { label: 'it → animal', text: "The animal didn't cross the street because it was too tired.", focus: 'it', layer: 5, head: 4 },
  { label: 'previous word', text: 'The quick brown fox jumps over the lazy dog.', focus: 'lazy', layer: 5, head: 12 },
  { label: 'copying', text: 'The cat sat on the mat. The cat sat on the', focus: null, layer: 6, head: 6 },
];

const AVG = 0;

function rowWeights(r: Gpt2Result, layer: number, head: number, q: number, hideStart: boolean): number[] {
  const seq = r.ids.length;
  const a = r.attentions[layer - 1];
  const heads = head === AVG ? Array.from({ length: r.heads }, (_, h) => h) : [head - 1];
  const row = Array.from({ length: seq }, (_, k) => {
    let s = 0;
    for (const h of heads) s += a[h * seq * seq + q * seq + k];
    return s / heads.length;
  });
  if (hideStart && q > 0) {
    row[0] = 0;
    const sum = row.reduce((x, y) => x + y, 0) || 1;
    return row.map((w) => w / sum);
  }
  return row;
}

export function AttentionPanel({ pipelineText }: { pipelineText?: string }) {
  return (
    <ModelGate models={['gpt2']} what="This panel">
      <AttentionInner pipelineText={pipelineText} />
    </ModelGate>
  );
}

function AttentionInner({ pipelineText }: { pipelineText?: string }) {
  const pipeline = pipelineText !== undefined;
  const [example, setExample] = useState(EXAMPLES[0]);
  const [ownText, setOwnText] = useState(EXAMPLES[0].text);
  const [layer, setLayer] = useState(5);
  const [head, setHead] = useState(4);
  const [query, setQuery] = useState<number | null>(null);
  const [hideStart, setHideStart] = useState(true);
  const [view, setView] = useState<'sentence' | 'matrix'>('sentence');
  const text = pipeline ? pipelineText : ownText;
  const { result, busy } = useGpt2(text);

  const labels = useMemo((): TokenLabel[] => {
    if (!result) return [];
    const pieces = result.ids.slice(1).map((id, i) => pieceFromToken(id, result.tokens[i + 1], result.texts[i + 1]));
    const start: TokenLabel = { text: '⟨start⟩', partial: false, note: null };
    return [start, ...labelTokens(pieces).map((l) => ({ ...l, text: visible(l.text) }))];
  }, [result]);

  // When a new sentence arrives, point at the example's focus word, or the last token.
  useEffect(() => {
    if (!result) return;
    const focus = !pipeline && example.text === text ? example.focus : null;
    const idx = focus ? result.texts.findLastIndex((t) => t.trim() === focus) : -1;
    setQuery(idx > 0 ? idx : result.ids.length - 1);
  }, [result, example, pipeline, text]);

  if (!result) return <p className="muted">{busy ? 'Running GPT-2…' : 'Type a sentence.'}</p>;
  const seq = result.ids.length;
  const q = Math.min(query ?? seq - 1, seq - 1);
  const row = rowWeights(result, layer, head, q, hideStart);
  const rowMax = Math.max(...row.slice(hideStart ? 1 : 0, q + 1), 1e-6);

  return (
    <div className="panel-body">
      {!pipeline && (
        <>
          <Examples
            items={EXAMPLES}
            active={example.text === ownText ? example.label : undefined}
            onPick={(e) => {
              setExample(e);
              setOwnText(e.text);
              setLayer(e.layer);
              setHead(e.head);
            }}
          />
          <input className="input-big mono" value={ownText} spellCheck={false} onChange={(e) => setOwnText(e.target.value)} />
        </>
      )}

      <div className="row-controls">
        <Segmented
          label="View"
          value={view}
          onChange={setView}
          options={[
            { value: 'sentence', label: 'Sentence' },
            { value: 'matrix', label: 'Matrix' },
          ]}
        />
        <Toggle label="Hide the start token" checked={hideStart} onChange={setHideStart} />
        <span className="muted small">
          Layer {layer}, {head === AVG ? 'average of all 12 heads' : `head ${head}`}
        </span>
      </div>

      {view === 'sentence' ? (
        <div className="attn-sentence" aria-label="Attention from the selected token">
          {labels.map((label, k) => {
            if (k === 0 && hideStart) return null;
            const future = k > q;
            const w = future ? 0 : row[k];
            return (
              <button
                key={k}
                type="button"
                className={`attn-token${k === q ? ' is-query' : ''}${future ? ' is-future' : ''}${!future && k !== q && w / rowMax > 0.55 ? ' is-strong' : ''}${label.partial ? ' is-partial' : ''}`}
                style={{ ['--w' as string]: future || k === q ? 0 : w / rowMax }}
                onClick={() => setQuery(k)}
                title={[future ? 'Later tokens are not visible yet' : `${(w * 100).toFixed(1)}%`, label.note].filter(Boolean).join('. ')}
              >
                <span className="attn-text">{label.text}</span>
                <span className="attn-weight">{future ? '' : `${Math.round(w * 100)}`}</span>
              </button>
            );
          })}
        </div>
      ) : (
        <Matrix result={result} layer={layer} head={head} hideStart={hideStart} labels={labels.map((l) => l.text)} query={q} onQuery={setQuery} />
      )}
      <p className="muted small">
        {view === 'sentence'
          ? `Click a token to see where it looks. Numbers are attention in percent; tokens after it are greyed out because the model cannot see ahead.`
          : 'Each row is a token looking back at earlier tokens. Darker means more attention; shading is relative to the strongest link in each row.'}
      </p>

      <section className="subsection">
        <h3>All 144 heads for this token</h3>
        <HeadGrid result={result} q={q} hideStart={hideStart} layer={layer} head={head} onPick={(l, h) => { setLayer(l); setHead(h); }} />
      </section>
    </div>
  );
}

function Matrix({
  result,
  layer,
  head,
  hideStart,
  labels,
  query,
  onQuery,
}: {
  result: Gpt2Result;
  layer: number;
  head: number;
  hideStart: boolean;
  labels: string[];
  query: number;
  onQuery(q: number): void;
}) {
  const seq = result.ids.length;
  const start = hideStart ? 1 : 0;
  const n = seq - start;
  const cell = Math.max(14, Math.min(34, Math.floor(620 / n)));
  const left = 120;
  const top = 110;
  const rows = Array.from({ length: n }, (_, i) => {
    const q = i + start;
    const w = rowWeights(result, layer, head, q, hideStart);
    const max = Math.max(...w.slice(start, q + 1), 1e-6);
    return { q, w, max };
  });
  return (
    <div className="matrix-wrap">
      <svg className="matrix" viewBox={`0 0 ${left + n * cell + 8} ${top + n * cell + 8}`} style={{ maxWidth: left + n * cell + 8 }}>
        {labels.slice(start).map((l, i) => (
          <text key={`c${i}`} className="mx-col" transform={`translate(${left + i * cell + cell / 2},${top - 8}) rotate(-55)`}>
            {l}
          </text>
        ))}
        {rows.map(({ q, w, max }, i) => (
          <g key={q} className={q === query ? 'mx-row is-query' : 'mx-row'} onClick={() => onQuery(q)}>
            <text className="mx-rowlabel" x={left - 8} y={top + i * cell + cell / 2 + 4}>
              {labels[q]}
            </text>
            {w.slice(start).map((v, j) =>
              j + start <= q ? (
                <rect key={j} x={left + j * cell} y={top + i * cell} width={cell - 1} height={cell - 1} className="mx-cell" opacity={0.06 + 0.94 * (v / max)}>
                  <title>{`${labels[q]} → ${labels[j + start]}: ${(v * 100).toFixed(1)}%`}</title>
                </rect>
              ) : (
                <rect key={j} x={left + j * cell} y={top + i * cell} width={cell - 1} height={cell - 1} className="mx-masked" />
              ),
            )}
          </g>
        ))}
      </svg>
    </div>
  );
}

function HeadGrid({
  result,
  q,
  hideStart,
  layer,
  head,
  onPick,
}: {
  result: Gpt2Result;
  q: number;
  hideStart: boolean;
  layer: number;
  head: number;
  onPick(layer: number, head: number): void;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const wrap = useRef<HTMLDivElement>(null);
  const [avail, setAvail] = useState(0);
  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const observer = new ResizeObserver(([entry]) => setAvail(entry.contentRect.width));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  const seq = result.ids.length;
  const start = hideStart ? 1 : 0;
  const cols = q + 1 - start;
  const tileH = 22;
  const gap = 6;
  const labelW = 26;
  // Tiles shrink so all 12 heads fit the panel; under 28px wide the grid scrolls instead.
  const fit = avail ? Math.floor((avail - labelW) / 12) - gap : 78;
  const tileW = Math.max(28, Math.min(cols * 7, 78, fit));
  const width = labelW + 12 * (tileW + gap);
  const height = 18 + 12 * (tileH + gap);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    const ctx = canvas.getContext('2d')!;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, width, height);
    const styles = getComputedStyle(canvas);
    const accent = styles.getPropertyValue('--signal').trim() || '#2f4be0';
    const ink = styles.getPropertyValue('--ink-muted').trim() || '#555';
    ctx.font = '11px "Instrument Sans", sans-serif';
    ctx.fillStyle = ink;
    for (let h = 0; h < 12; h++) ctx.fillText(`${h + 1}`, labelW + h * (tileW + gap) + tileW / 2 - 4, 11);
    for (let l = 0; l < 12; l++) {
      const y = 18 + l * (tileH + gap);
      ctx.fillStyle = ink;
      ctx.fillText(`L${l + 1}`, 0, y + 15);
      for (let h = 0; h < 12; h++) {
        const x = labelW + h * (tileW + gap);
        const w = rowWeights(result, l + 1, h + 1, q, hideStart).slice(start, q + 1);
        const cw = tileW / w.length;
        // Absolute scale (sqrt for visibility): a focused head shows one dark cell, a diffuse head stays pale.
        w.forEach((v, j) => {
          ctx.globalAlpha = 0.04 + 0.96 * Math.sqrt(v);
          ctx.fillStyle = accent;
          ctx.fillRect(x + j * cw, y, Math.max(cw - 0.5, 0.5), tileH);
        });
        ctx.globalAlpha = 1;
        if (l + 1 === layer && h + 1 === head) {
          ctx.strokeStyle = ink;
          ctx.lineWidth = 2;
          ctx.strokeRect(x - 2, y - 2, tileW + 4, tileH + 4);
        }
      }
    }
  }, [result, q, hideStart, layer, head, seq, start, tileW, width, height]);

  return (
    <div className="headgrid-wrap" ref={wrap}>
      <canvas
        ref={ref}
        className="headgrid"
        style={{ width, height }}
        onClick={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const x = e.clientX - rect.left - labelW;
          const y = e.clientY - rect.top - 18;
          const h = Math.floor(x / (tileW + gap));
          const l = Math.floor(y / (tileH + gap));
          if (h >= 0 && h < 12 && l >= 0 && l < 12) onPick(l + 1, h + 1);
        }}
      />
      <p className="muted small">
        Rows are layers, columns are heads. Each tile is the selected token's attention over the sentence, left to right.
        One dark cell means the head is focused; pale stripes mean it spreads out. Click a tile to open that head.{' '}
        <button type="button" className="link" onClick={() => onPick(layer, AVG)}>
          Average layer {layer}
        </button>
      </p>
    </div>
  );
}

import { useMemo } from 'react';
import { hex, segment, visible, type TokenPiece } from '../lib/bytes.ts';

export const HIGHLIGHTS = 6;

export function TokenChips({
  pieces,
  showIds = false,
  className = '',
}: {
  pieces: TokenPiece[];
  showIds?: boolean;
  className?: string;
}) {
  const segments = useMemo(() => segment(pieces), [pieces]);
  return (
    <div className={`chips ${className}`}>
      {segments.map((s, i) =>
        s.kind === 'token' ? (
          <span key={i} className={`chip hl-${s.token % HIGHLIGHTS}`} title={`Token id ${s.id}`}>
            <span className="chip-text">{visible(s.text)}</span>
            {showIds && <span className="chip-id">{s.id}</span>}
          </span>
        ) : s.kind === 'incomplete' ? (
          <span key={i} className={`chip chip-partial hl-${s.token % HIGHLIGHTS}`} title={`Bytes ${hex(s.bytes)} start a character`}>
            <span className="chip-text">{hex(s.bytes)}…</span>
            {showIds && <span className="chip-id">{s.id}</span>}
          </span>
        ) : (
          <span
            key={i}
            className="chip chip-split"
            title={`“${s.text}” is split across ${s.parts.length} tokens: bytes ${s.parts.map((p) => hex(p.bytes)).join(' | ')}`}
          >
            <span className="split-bg" aria-hidden="true">
              {s.parts.map((p, j) => (
                <span key={j} className={`hl-${p.token % HIGHLIGHTS}`} style={{ flexGrow: p.bytes.length }} />
              ))}
            </span>
            <span className="chip-text">{visible(s.text)}</span>
            {showIds && <span className="chip-id">{s.parts.map((p) => p.id).join(' ')}</span>}
          </span>
        ),
      )}
    </div>
  );
}

export interface Bar {
  id: number;
  label: string;
  /** Tooltip text, e.g. which character a byte token belongs to. */
  note?: string | null;
  p: number;
  /** Probability before temperature / top-p, drawn as an outline. */
  ghost?: number;
  muted?: boolean;
  marked?: boolean;
}

export function ProbBars({ bars, onPick, max }: { bars: Bar[]; onPick?(id: number): void; max?: number }) {
  const scale = max ?? Math.max(0.01, ...bars.map((b) => Math.max(b.p, b.ghost ?? 0)));
  return (
    <ol className="bars">
      {bars.map((b) => (
        <li key={b.id} className={`bar-row${b.muted ? ' is-muted' : ''}${b.marked ? ' is-marked' : ''}`}>
          <button
            type="button"
            className={`bar-label${b.note ? ' is-partial' : ''}`}
            onClick={() => onPick?.(b.id)}
            disabled={!onPick}
            title={b.note ? `${b.note}. Token id ${b.id}` : `Token id ${b.id}`}
          >
            {b.label}
          </button>
          <span className="bar-track">
            {b.ghost !== undefined && <span className="bar-ghost" style={{ width: `${(b.ghost / scale) * 100}%` }} />}
            <span className="bar-fill" style={{ width: `${(b.p / scale) * 100}%` }} />
          </span>
          <span className="bar-value">{formatP(b.p)}</span>
        </li>
      ))}
    </ol>
  );
}

export function formatP(p: number): string {
  if (p >= 0.995) return '100%';
  if (p >= 0.1) return `${Math.round(p * 100)}%`;
  if (p >= 0.001) return `${(p * 100).toFixed(1)}%`;
  if (p === 0) return '0%';
  return '<0.1%';
}

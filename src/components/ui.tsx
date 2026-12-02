import { type ReactNode } from 'react';
import { engine, sizeMb, useEngineStatus } from '../lib/client.ts';
import { MODELS, type ModelKey } from '../lib/models.ts';

export function Examples<T extends { label: string }>({
  items,
  onPick,
  active,
}: {
  items: T[];
  onPick(item: NoInfer<T>): void;
  active?: string;
}) {
  return (
    <div className="examples" role="group" aria-label="Prepared examples">
      {items.map((item) => (
        <button
          key={item.label}
          type="button"
          className={item.label === active ? 'example is-active' : 'example'}
          onClick={() => onPick(item)}
        >
          {item.label}
        </button>
      ))}
    </div>
  );
}

export function Slider({
  label,
  value,
  min,
  max,
  step,
  onChange,
  format = (v) => v.toFixed(2),
  hint,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange(v: number): void;
  format?(v: number): string;
  hint?: string;
}) {
  return (
    <label className="slider">
      <span className="slider-label">
        {label} <output>{format(value)}</output>
      </span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(+e.target.value)} />
      {hint && <span className="slider-hint">{hint}</span>}
    </label>
  );
}

export function Segmented<T extends string | number>({
  options,
  value,
  onChange,
  label,
}: {
  options: { value: NoInfer<T>; label: string }[];
  value: T;
  onChange(v: NoInfer<T>): void;
  label: string;
}) {
  return (
    <div className="segmented" role="radiogroup" aria-label={label}>
      {options.map((o) => (
        <button
          key={String(o.value)}
          type="button"
          role="radio"
          aria-checked={o.value === value}
          className={o.value === value ? 'is-on' : ''}
          onClick={() => onChange(o.value)}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Toggle({ label, checked, onChange }: { label: string; checked: boolean; onChange(v: boolean): void }) {
  return (
    <label className="toggle">
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <span>{label}</span>
    </label>
  );
}

function mb(bytes: number): string {
  return `${Math.round(bytes / 1e6)} MB`;
}

/** Renders children once every listed model is loaded; otherwise offers to load them. */
export function ModelGate({ models, children, what }: { models: ModelKey[]; children: ReactNode; what: string }) {
  const status = useEngineStatus();
  const missing = models.filter((k) => status.models[k].state !== 'ready');
  if (missing.length === 0) return <>{children}</>;
  const total = missing.reduce((s, k) => s + sizeMb(k), 0);
  return (
    <div className="gate">
      <p>
        {what} runs {missing.map((k) => MODELS[k].label).join(' and ')} in this browser. It downloads once ({total} MB)
        and is cached after that.
      </p>
      <ul className="gate-list">
        {missing.map((k) => {
          const s = status.models[k];
          return (
            <li key={k}>
              <span>{MODELS[k].label}</span>
              {s.state === 'loading' ? (
                <span className="gate-progress">
                  <progress value={s.loaded} max={s.total || 1} />
                  {s.total > 0 ? `${mb(s.loaded)} of ${mb(s.total)}` : 'Starting'}
                </span>
              ) : s.state === 'error' ? (
                <span className="error">Loading failed: {s.message}</span>
              ) : null}
            </li>
          );
        })}
      </ul>
      <button
        type="button"
        className="primary"
        disabled={missing.every((k) => status.models[k].state === 'loading')}
        onClick={() => missing.forEach((k) => engine.load(k).catch(() => undefined))}
      >
        Load {missing.length > 1 ? 'models' : 'model'}
      </button>
    </div>
  );
}

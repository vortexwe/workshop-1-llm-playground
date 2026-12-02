import { useMemo, useState } from 'react';
import { Examples, Segmented, Toggle } from '../components/ui.tsx';
import { TokenChips } from '../components/tokens.tsx';
import { TOKENIZER_ORDER, TOKENIZERS, type TokenizerKey } from '../lib/models.ts';
import { segment } from '../lib/bytes.ts';
import { tokenize, useTokenizers } from '../lib/tokenizers.ts';

const EXAMPLES = [
  { label: 'strawberry', text: "How many r's are in the word strawberry?" },
  { label: 'English', text: 'Sarah lost her keys, so she asked John to help her find them.' },
  { label: 'Srpski', text: 'Sara je izgubila ključeve, pa je zamolila Džona da joj pomogne da ih pronađe.' },
  { label: 'Ћирилица', text: 'Сара је изгубила кључеве, па је замолила Џона да јој помогне да их пронађе.' },
  { label: 'Code', text: 'def add(a, b):\n    return a + b' },
  { label: 'Numbers', text: '1234567 + 7654321 = 8888888' },
  { label: 'Emoji', text: 'Shipping on Friday 🚀🎉' },
];

const LANGUAGES = [
  { key: 'en', label: 'English', text: EXAMPLES[1].text },
  { key: 'lat', label: 'Serbian, Latin', text: EXAMPLES[2].text },
  { key: 'cyr', label: 'Serbian, Cyrillic', text: EXAMPLES[3].text },
];

function vocabLabel(n: number): string {
  return `${Math.round(n / 1000)}k`;
}

export function TokenizationPanel({ pipelineText }: { pipelineText?: string }) {
  const pipeline = pipelineText !== undefined;
  const [key, setKey] = useState<TokenizerKey>('gpt2');
  const [ownText, setOwnText] = useState(EXAMPLES[0].text);
  const [showIds, setShowIds] = useState(false);
  const [active, setActive] = useState<string | undefined>(EXAMPLES[0].label);
  const tokenizers = useTokenizers(TOKENIZER_ORDER);
  const tokenizer = tokenizers[key];
  const text = pipeline ? pipelineText : ownText;

  const pieces = useMemo(() => (tokenizer ? tokenize(tokenizer, text) : []), [tokenizer, text]);
  const splitChars = useMemo(() => segment(pieces).filter((s) => s.kind === 'split').length, [pieces]);
  const chars = [...text].length;

  const compare = useMemo(
    () =>
      TOKENIZER_ORDER.map((k) => ({
        key: k,
        counts: LANGUAGES.map((l) => (tokenizers[k] ? tokenize(tokenizers[k]!, l.text).length : null)),
      })),
    [tokenizers],
  );
  const maxCount = Math.max(1, ...compare.flatMap((r) => r.counts.map((c) => c ?? 0)));

  return (
    <div className="panel-body">
      {!pipeline && (
        <>
          <Examples
            items={EXAMPLES}
            active={active}
            onPick={(e) => {
              setOwnText(e.text);
              setActive(e.label);
            }}
          />
          <textarea
            className="input-big mono"
            rows={3}
            value={ownText}
            spellCheck={false}
            onChange={(e) => {
              setOwnText(e.target.value);
              setActive(undefined);
            }}
          />
        </>
      )}

      <div className="row-controls">
        <Segmented
          label="Tokenizer"
          value={key}
          onChange={setKey}
          options={TOKENIZER_ORDER.map((k) => ({
            value: k,
            label: `${TOKENIZERS[k].label} (${TOKENIZERS[k].year}, ${vocabLabel(TOKENIZERS[k].vocab)} tokens)`,
          }))}
        />
        <Toggle label="Show token ids" checked={showIds} onChange={setShowIds} />
      </div>

      {tokenizer ? (
        <>
          <TokenChips pieces={pieces} showIds={showIds} className="chips-big" />
          <p className="count-line">
            <strong>{chars}</strong> characters became <strong>{pieces.length}</strong> tokens
            {pieces.length > 0 && <>, about {(chars / pieces.length).toFixed(1)} characters per token</>}.
            {splitChars > 0 && (
              <>
                {' '}
                {splitChars === 1 ? 'One character is' : `${splitChars} characters are`} cut between tokens (two colours,
                dashed line): the model gets their raw bytes, not the letter.
              </>
            )}
          </p>
        </>
      ) : (
        <p className="muted">Loading the {TOKENIZERS[key].label} tokenizer…</p>
      )}

      {!pipeline && (
        <section className="subsection">
          <h3>The same sentence, three ways</h3>
          <table className="compare">
            <thead>
              <tr>
                <th>Tokenizer</th>
                {LANGUAGES.map((l) => (
                  <th key={l.key}>{l.label}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {compare.map((row) => (
                <tr key={row.key}>
                  <th>{TOKENIZERS[row.key].label}</th>
                  {row.counts.map((c, i) => (
                    <td key={i}>
                      <button
                        type="button"
                        className="cell-button"
                        onClick={() => {
                          setKey(row.key);
                          setOwnText(LANGUAGES[i].text);
                          setActive(undefined);
                        }}
                      >
                        <span className="cell-bar" style={{ width: `${((c ?? 0) / maxCount) * 100}%` }} />
                        <span className="cell-num">{c ?? '…'}</span>
                        {i > 0 && c !== null && row.counts[0] ? (
                          <span className="cell-ratio">{(c / row.counts[0]).toFixed(1)}×</span>
                        ) : null}
                      </button>
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted small">
            Same meaning, different bill: you pay per token, and each token also uses up context window. Click a cell to
            see the split.
          </p>
        </section>
      )}
    </div>
  );
}

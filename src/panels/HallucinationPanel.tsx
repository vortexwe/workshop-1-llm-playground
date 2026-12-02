import { useState } from 'react';
import { Examples, ModelGate, Slider, Toggle } from '../components/ui.tsx';
import { ProbBars } from '../components/tokens.tsx';
import { labelInContext, labelTokens, pieceFromToken, visible } from '../lib/bytes.ts';
import { engine } from '../lib/client.ts';
import type { Step } from '../lib/engine.ts';
import { encodeIds, useTokenizer } from '../lib/tokenizers.ts';

const EXAMPLES = [
  {
    label: 'Known fact',
    question: 'What is the capital of France?',
    source: 'France is a country in Western Europe. Its capital and largest city is Paris.',
  },
  {
    label: "Tesla's Nobel Prize",
    question: 'In which year did Nikola Tesla win the Nobel Prize in Physics?',
    source: 'Nikola Tesla was never awarded a Nobel Prize.',
  },
  {
    label: 'Made-up API',
    question: 'What does the Python function requests.fetch_json() return?',
    source: 'The requests library has no fetch_json() function. To parse a JSON response, call requests.get(url).json().',
  },
  {
    label: 'First person on Mars',
    question: 'Who was the first person to walk on Mars?',
    source: 'No person has walked on Mars. Only robotic landers and rovers have reached its surface.',
  },
  {
    label: 'Paper that does not exist',
    question: 'Summarize the 2019 paper "Recursive Tokenizers for Balkan Languages" by Petrović and Ilić.',
    source: 'Search of arXiv, the ACL Anthology and Google Scholar: no paper with this title or these authors exists.',
  },
  {
    label: "Sarah's keys",
    question: 'Sarah lost her keys, so she asked John to help her find them. Where did Sarah leave her keys?',
    source: 'Sarah left her keys in the kitchen, under the mail.',
  },
  {
    label: 'John hid the keys?',
    question: "Sarah lost her keys, so she asked John to help her find them. Why did John hide Sarah's keys?",
    source: "Nobody hid Sarah's keys. She lost them herself.",
  },
  {
    label: 'Letters in strawberry',
    question: 'How many times does the letter r appear in the word strawberry?',
    source: 'The word strawberry is spelled s-t-r-a-w-b-e-r-r-y.',
  },
];

function uncertainty(p: number): string {
  if (p >= 0.9) return 'u0';
  if (p >= 0.6) return 'u1';
  if (p >= 0.3) return 'u2';
  return 'u3';
}

export function HallucinationPanel() {
  return (
    <ModelGate models={['qwenInstruct']} what="This panel">
      <Inner />
    </ModelGate>
  );
}

function Inner() {
  const tokenizer = useTokenizer('qwen');
  const [example, setExample] = useState(EXAMPLES[1]);
  const [question, setQuestion] = useState(EXAMPLES[1].question);
  const [withSource, setWithSource] = useState(false);
  const [temperature, setTemperature] = useState(0);
  const [steps, setSteps] = useState<Step[]>([]);
  const [picked, setPicked] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);

  const source = example.question === question ? example.source : null;

  const run = async () => {
    if (!tokenizer || busy) return;
    setBusy(true);
    setSteps([]);
    setPicked(null);
    try {
      const content =
        withSource && source
          ? // Small models follow this phrasing more reliably than a "Source: … Question: …" layout.
            `Fact: ${source} Using only this fact, answer: ${question}`
          : question;
      const prompt = await engine.chatTemplate('qwenInstruct', [{ role: 'user', content }]);
      const collected: Step[] = [];
      await engine.generate('qwenInstruct', { ids: encodeIds(tokenizer, prompt), maxNewTokens: 90, temperature, topP: 1 }, (s) => {
        collected.push(s);
        setSteps([...collected]);
      });
    } finally {
      setBusy(false);
    }
  };

  const shown = steps.filter((s) => s.text !== '<|im_end|>');
  const pieces = shown.map((s) => pieceFromToken(s.id, s.token, s.text));
  const labels = labelTokens(pieces);
  const unsure = shown.filter((s) => s.p < 0.5).length;
  const sel = picked !== null ? shown[picked] : null;

  return (
    <div className="panel-body">
      <Examples
        items={EXAMPLES}
        active={example.question === question ? example.label : undefined}
        onPick={(e) => {
          setExample(e);
          setQuestion(e.question);
          setSteps([]);
        }}
      />
      <div className="composer">
        <input value={question} onChange={(e) => setQuestion(e.target.value)} />
        <button type="button" className="primary" disabled={busy || !tokenizer} onClick={run}>
          {busy ? 'Answering…' : 'Ask'}
        </button>
      </div>
      <div className="row-controls">
        <Toggle label={source ? 'Give it a source' : 'Give it a source (prepared examples only)'} checked={withSource && !!source} onChange={setWithSource} />
        <Slider label="Temperature" value={temperature} min={0} max={1.5} step={0.05} onChange={setTemperature} />
      </div>
      {withSource && source && (
        <p className="source-note">
          Source given to the model: {source} A 0.5B model still ignores a source more often than large models do, so
          the last step is always to verify.
        </p>
      )}

      {shown.length > 0 && (
        <>
          <div className="halluc-answer" aria-live="polite">
            {shown.map((s, i) => (
              <button
                key={i}
                type="button"
                className={`h-token ${uncertainty(s.p)}${picked === i ? ' is-picked' : ''}${labels[i].partial ? ' is-partial' : ''}`}
                onClick={() => setPicked(i)}
                title={[`${(s.p * 100).toFixed(1)}% sure`, labels[i].note].filter(Boolean).join('. ')}
              >
                {labels[i].text}
              </button>
            ))}
          </div>
          <ul className="legend">
            <li className="u0">90% or more</li>
            <li className="u1">60–90%</li>
            <li className="u2">30–60%</li>
            <li className="u3">under 30%</li>
          </ul>
          {!busy && (
            <p className="count-line">
              {unsure === 0 ? (
                <>
                  Every one of the <strong>{shown.length}</strong> tokens was picked with more than 50% probability. The
                  model is just as sure when it is wrong.
                </>
              ) : (
                <>
                  The model was under 50% sure on <strong>{unsure}</strong> of {shown.length} tokens and wrote them in the
                  same confident tone.
                </>
              )}{' '}
              Click a token to see what else it considered.
            </p>
          )}
        </>
      )}

      {sel && (
        <section className="subsection">
          <h3>
            Instead of “{labels[picked!].text}” it could have written
          </h3>
          <ProbBars
            bars={sel.top.map((a) => {
              const label = labelInContext(pieces.slice(0, picked!), pieceFromToken(a.id, a.token, a.text));
              return { id: a.id, label: visible(label.text), note: label.note, p: a.p, marked: a.id === sel.id };
            })}
          />
        </section>
      )}
    </div>
  );
}

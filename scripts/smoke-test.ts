// Runs the engine in Node (CPU) against the real models.
// Usage: node scripts/smoke-test.ts [--qwen]
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as engine from '../src/lib/engine.ts';
import { distribution, topK } from '../src/lib/sampling.ts';
import { dot } from '../src/lib/pca.ts';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
engine.configure({ device: 'cpu', localModelPath: path.join(root, 'public', 'models') + '/' });

function check(label: string, ok: boolean, detail = ''): void {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${detail ? `  (${detail})` : ''}`);
  if (!ok) process.exitCode = 1;
}

// GPT-2 with attention outputs
const sentence = "Sarah lost her keys, so she asked John to help her find them.";
const g = await engine.gpt2Forward(sentence);
check('gpt2 returns 12 attention layers', g!.attentions.length === 12 && g!.heads === 12);
const seq = g!.ids.length;
const from = g!.texts.findLastIndex((t) => t.trim() === 'them');
const to = g!.texts.findIndex((t) => t.trim() === 'keys');
const l5h4 = g!.attentions[4][3 * seq * seq + from * seq + to];
check('layer 5 head 4: "them" attends to "keys"', l5h4 > 0.5, l5h4.toFixed(3));

const capital = await engine.gpt2Forward('The capital of France is the city of');
const dist = distribution(capital!.logits, 1, 1);
const best = await Promise.all(topK(dist.probs, 5).map(async (i) => `${JSON.stringify(await engine.decode('gpt2', [i]))} ${dist.probs[i].toFixed(2)}`));
console.log('      gpt2 next token after "...the city of":', best.join(', '));

// Embeddings
const [king, queen, pizza] = await engine.embed(['king', 'queen', 'pizza']);
const kq = dot(king, queen);
const kp = dot(king, pizza);
check('minilm: king is closer to queen than to pizza', kq > kp + 0.2, `${kq.toFixed(3)} vs ${kp.toFixed(3)}`);

if (process.argv.includes('--qwen')) {
  const prompt = await engine.chatTemplate('qwenInstruct', [{ role: 'user', content: 'What is the capital of France?' }]);
  check('qwen chat template has im_start markers', prompt.includes('<|im_start|>assistant'));
  const { ids } = await engine.encode('qwenInstruct', prompt);
  const steps = await engine.generate('qwenInstruct', { ids, maxNewTokens: 12, temperature: 0, topP: 1 }, () => {});
  const text = steps.map((s) => s.text).join('');
  check('qwen instruct answers with Paris', /Paris/.test(text), JSON.stringify(text));
  check('step probabilities are in (0, 1]', steps.every((s) => s.p > 0 && s.p <= 1));
  const logits = await engine.nextTokenLogits('qwenInstruct', ids);
  check('nextTokenLogits matches first generated token', topK(logits, 1)[0] === steps[0].id);
}

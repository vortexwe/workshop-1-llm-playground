# LLM Playground (Workshop 1)

Interactive companion for "What happens when you type a prompt". Every model runs in the browser
(transformers.js, WebGPU or WASM); there is no server.

## Setup

```sh
npm install
# GPT-2 with its attention weights exposed as outputs (~127 MB, written to public/models, gitignored)
uv run --with onnx --with numpy scripts/patch_gpt2_attention.py
npm run dev            # http://localhost:5173
```

Offline at the venue: `npm run build && npm run preview`. Hugging Face models are cached by the browser after
the first load, so load them once on the presentation laptop beforehand.

## Before the workshop

1. Open the app in Chrome on the presentation laptop and click **Load all** (about 1.7 GB the first time).
2. The top bar should say **WebGPU** and every model **ready**.
3. Optional: in Context window, run the scripted conversation once and click **Save as backup**. If the live
   model misbehaves on the day, **Replay backup** plays that run back without the model.

## Presenting

- **One concept** mode follows the seven topics; keys `1`–`7` jump, `←` `→` step.
- **Whole pipeline** mode (`#pipeline`) sends one prompt through tokens → embeddings → attention → next token.
- URL options: `?device=wasm` forces CPU; `?qwen=q4|q4f16|q8|fp16` picks the Qwen weights.

## Demo script (outputs observed on an Apple GPU, WebGPU)

| Panel | Do | You will see |
| --- | --- | --- |
| Tokenization | Click the GPT-2 / Serbian Cyrillic cell in the comparison table | 87 tokens vs 15 for the English story (5.8×); most Cyrillic letters split into byte fragments shown as hex boxes |
| Embeddings | Arithmetic presets | king − man + woman → queen (0.58); Belgrade − Serbia + Japan → Tokyo |
| Attention | "them → keys" preset | Layer 5 head 4: "them" puts 97% of its attention on "keys" |
| Generating | Qwen base, "Capital", then temperature 0.4 | " Paris" 34% and " ______" 17% (it has seen fill-in-the-blank worksheets); at 0.4, Paris 82% |
| Generating | Generate 5 continuations at temperature 1, then at 0 | Five different endings (one: "the capital of Belgium, Switzerland, Germany"), then five identical ones |
| Generating | "Keys: sure", then "Keys: unsure" (switch to GPT-2), top-p 0.9 | 6 tokens left after "…find" (" them" first); 452 after "…so she" (" went", " had", " took") |
| Context window | "Name said at the start", Send next until the end | After the intro falls out, "What is my name?" → "My name is Qwen…" (the template's default system prompt) |
| Context window | Start over, pin the system prompt + memory notes, repeat | "Your name is Sarah." |
| Base → Assistant | "Resume" preset | Base continues as Ana ("I am a 25 year old… registered nurse"); instruct replies "Hello Ana! I'm here to help" |
| Base → Assistant | "Lost keys" preset | Base writes a quiz ("A. The kitchen. B. The bedroom… Answer: B", then an immune-system question); instruct: "To find your lost keys, you should start by checking your home or office…" |
| Hallucination | "Tesla's Nobel Prize" | "won in 1901… with his brother, Alexander Graham Bell", false parts shaded as low confidence |
| Hallucination | Same, with "Give it a source" | "Nikola Tesla did not win the Nobel Prize" |
| Hallucination | "Sarah's keys", then with a source | Invents "John was the one who found the lost keys and returned them" (" John" 12%, " found" 20%); with the source: "Sarah left her keys under the mail." |
| Hallucination | "John hid the keys?" | "because he was concerned about Sarah's safety and security"; the source does not stop it on this 0.5B model |
| Hallucination | "Letters in strawberry" | "twice", with every token above 50% confidence |
| Pipeline | "Sarah lost her keys…", click " them" | Next token " them" at 67%; after adding it, attention shows "them" → "keys" |

Known limits of the 0.5B model: with a source it fixes the Tesla answer but still gets the API, Mars and
strawberry questions wrong (worth saying out loud: verify). Qwen's base model answers simple factual questions
like an assistant, which is why the Resume and Poem presets are the ones that show the difference.

## Models

| Panel | Model | Download |
| --- | --- | --- |
| Tokenization | GPT-2, GPT-4o, Qwen2.5 tokenizers | ~20 MB |
| Embeddings | `Xenova/all-MiniLM-L6-v2` int8 | 23 MB |
| Attention, pipeline | GPT-2 small int8, patched to output attention | 127 MB (local) |
| Generating, context, base → assistant, hallucination | `onnx-community/Qwen2.5-0.5B` and `-Instruct`, q4 | 786 MB each |

Qwen's q4f16 variant is smaller (483 MB) but produced wrong predictions on WebGPU here while the same weights
were correct on CPU, so the app uses q4 (4-bit weights, fp32 activations) on WebGPU.

## Checks

```sh
npm run typecheck
node scripts/smoke-test.ts          # GPT-2 attention and MiniLM in Node
node scripts/smoke-test.ts --qwen   # also Qwen instruct (downloads ~500 MB once)
```

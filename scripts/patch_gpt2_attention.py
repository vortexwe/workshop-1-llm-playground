"""Build a GPT-2 ONNX model that also returns its attention weights.

Downloads Xenova/gpt2 (int8 decoder, ~127 MB) and exposes each layer's attention
Softmax as an extra graph output `attentions.<layer>` [batch, heads, seq, seq].

Run:  uv run --with onnx --with numpy scripts/patch_gpt2_attention.py
"""

import pathlib
import urllib.request

import onnx
from onnx import TensorProto, helper

REPO = "https://huggingface.co/Xenova/gpt2/resolve/main"
FILES = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"]
SOURCE_MODEL = "onnx/decoder_model_quantized.onnx"

OUT_DIR = pathlib.Path(__file__).resolve().parent.parent / "public" / "models" / "gpt2-attention"


def download(name: str, dest: pathlib.Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return
    print(f"downloading {name}")
    urllib.request.urlretrieve(f"{REPO}/{name}", dest)


def main() -> None:
    for name in FILES:
        download(name, OUT_DIR / name)
    raw = OUT_DIR / "onnx" / "_source.onnx"
    download(SOURCE_MODEL, raw)

    model = onnx.load(raw)
    graph = model.graph

    # Present key/values are not needed here (no generation with cache), drop them as outputs.
    keep = [o for o in graph.output if o.name == "logits"]
    del graph.output[:]
    graph.output.extend(keep)

    softmaxes = [n for n in graph.node if n.op_type == "Softmax" and "/attn/" in n.name]
    assert len(softmaxes) == 12, f"expected 12 attention softmax nodes, found {len(softmaxes)}"
    for node in softmaxes:
        layer = int(node.name.split("/h.")[1].split("/")[0])
        name = f"attentions.{layer}"
        graph.node.append(helper.make_node("Identity", [node.output[0]], [name], name=f"expose_{name}"))
        graph.output.append(
            helper.make_tensor_value_info(
                name, TensorProto.FLOAT, ["batch_size", 12, "sequence_length", "sequence_length"]
            )
        )

    onnx.checker.check_model(model)
    target = OUT_DIR / "onnx" / "model_quantized.onnx"
    onnx.save(model, target)
    raw.unlink()
    print(f"wrote {target} ({target.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()

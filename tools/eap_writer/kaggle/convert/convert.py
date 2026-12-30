"""On Kaggle, without a graphics card: puts the LoRA adapter into the weights of Qwen3.5 4B, makes one GGUF file of it (Q4_K_M, for Ollama and llama.cpp) and lets that file write test.jsonl once more, because a converted
and rounded model is another model than the one that was tested. The file names of the original weights stay as they are, so that the converter sees the model it knows. Out: eap-writer-q4_k_m.gguf, written_converted.jsonl."""
import glob
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

run = lambda c: subprocess.run(c, shell=True, check=True)  # noqa: E731
run(f"{sys.executable} -m pip install -q -U huggingface_hub safetensors 'transformers>=5' sentencepiece")
import requests  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

OUT, TMP = Path("/kaggle/working"), Path("/tmp/m")
folder = Path(glob.glob("/kaggle/input/**/adapter/adapter_config.json", recursive=True)[0]).parent
conf = json.loads((folder / "adapter_config.json").read_text())
scale = conf["lora_alpha"] / conf["r"]
lora = load_file(folder / "adapter_model.safetensors")
base = Path(snapshot_download("Qwen/Qwen3.5-4B"))
where = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
delta = {}
for k in lora:
    if ".lora_A." in k:
        name = k.replace(".lora_A.weight", ".weight").removeprefix("base_model.model.")
        name = name if name in where else name.replace("model.layers.", "model.language_model.layers.", 1)
        if name not in where:
            raise SystemExit(f"no weight for {k}")
        delta[name] = (k, k.replace(".lora_A.", ".lora_B."))
print(len(delta), "weights to change of", len(where), "scale", scale, flush=True)
if 2 * len(delta) != len(lora):
    raise SystemExit("parts of the adapter are left over")
TMP.mkdir()
for f in base.iterdir():
    if f.suffix != ".safetensors":
        shutil.copy(f.resolve(), TMP / f.name)
changed = 0
for part in sorted(set(where.values())):
    new = {}
    with safe_open(base / part, "pt") as s:
        meta = s.metadata()
        for n in s.keys():  # noqa: SIM118
            w = s.get_tensor(n)
            if n in delta:
                a, b = (lora[x].float() for x in delta[n])
                w = (w.float() + scale * (b @ a)).to(w.dtype)
                changed += 1
            new[n] = w.contiguous()
    save_file(new, TMP / part, metadata=meta)
print(changed, "weights changed", flush=True)
if changed != len(delta):
    raise SystemExit("not all weights were found")

run("git clone -q --depth 1 https://github.com/ggml-org/llama.cpp /tmp/lc && cd /tmp/lc && git log -1 --format=%H")
run(f"{sys.executable} -m pip install -q /tmp/lc/gguf-py")
run("cd /tmp/lc && cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF > /tmp/cmake.log 2>&1 && cmake --build build -j4 --target llama-quantize llama-server > /tmp/build.log 2>&1 || (tail -30 /tmp/cmake.log /tmp/build.log; false)")
print("built", flush=True)
gguf = OUT / "eap-writer-q4_k_m.gguf"
run(f"cd /tmp/lc && {sys.executable} convert_hf_to_gguf.py /tmp/m --outtype bf16 --outfile /tmp/full.gguf 2>&1 | tail -5")
run(f"/tmp/lc/build/bin/llama-quantize /tmp/full.gguf {gguf} Q4_K_M 4 2>&1 | tail -4")
print("GGUF", gguf.stat().st_size, hashlib.sha256(gguf.read_bytes()).hexdigest(), flush=True)

subprocess.Popen(["/tmp/lc/build/bin/llama-server", "-m", str(gguf), "-c", "4096", "-np", "1", "-t", "4", "--port", "8099", "--jinja"], stdout=open("/tmp/server.log", "w"), stderr=subprocess.STDOUT)
for _ in range(120):
    time.sleep(2)
    try:
        if requests.get("http://127.0.0.1:8099/health", timeout=5).ok:
            break
    except requests.RequestException:
        pass
else:
    raise SystemExit(Path("/tmp/server.log").read_text()[-3000:])
t0 = time.time()
rows = [json.loads(x) for x in open(glob.glob("/kaggle/input/**/test.jsonl", recursive=True)[0], encoding="utf-8")]
with open(OUT / "written_converted.jsonl", "w", encoding="utf-8") as w:
    for i, r in enumerate(rows):
        a = requests.post("http://127.0.0.1:8099/v1/chat/completions", timeout=1800, json={"messages": r["messages"], "temperature": 0, "max_tokens": 450, "chat_template_kwargs": {"enable_thinking": False}}).json()
        row = json.dumps({"id": r["id"], "text": a["choices"][0]["message"]["content"].strip()})
        w.write(row + "\n")
        print("ROW" + row, flush=True)
        if i % 10 == 9:
            print(i + 1, "texts,", round((time.time() - t0) / 60), "minutes", flush=True)
print("done", flush=True)

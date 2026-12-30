"""On Kaggle: tunes Qwen3.5 4B with LoRA on lessons.jsonl (messages, answer), then lets the untrained and the trained model write test.jsonl (id, messages). Only the answers count in the loss: the instructions and the
facts are read, not learned. Dams in the validation part are not in the training part. Out: adapter/, written_untrained.jsonl, written_trained.jsonl, log.json."""
import glob
import json
import math
import os
import random
import subprocess
import sys
import time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=5", "peft", "accelerate"], check=True)
import torch  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

NAME, EPOCHS, RATE, RANK, GROUP = "Qwen/Qwen3.5-4B", int(os.environ.get("EPOCHS", "3")), 1e-4, 16, 8
KIND = os.environ.get("KIND", "float16")
W = "/kaggle/working/"
random.seed(7)
torch.manual_seed(7)
find = lambda n: [json.loads(x) for x in open(glob.glob(f"/kaggle/input/**/{n}", recursive=True)[0], encoding="utf-8")]  # noqa: E731
lessons, test = find("lessons.jsonl"), find("test.jsonl")
tok = AutoTokenizer.from_pretrained(NAME)
tok.padding_side = "left"
ask = lambda m: tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)  # noqa: E731


def encode(r):
    a = tok(ask(r["messages"]), add_special_tokens=False)["input_ids"]
    b = tok(r["answer"].strip() + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
    return torch.tensor([a + b]), torch.tensor([[-100] * len(a) + b])


dams = sorted({r["id"].split("/")[0] for r in lessons})
aside = set(random.sample(dams, max(1, len(dams) // 10)))
train = [encode(r) for r in lessons if r["id"].split("/")[0] not in aside]
valid = [encode(r) for r in lessons if r["id"].split("/")[0] in aside]
print(len(train), "lessons,", len(valid), "for validation from", len(aside), "dams;", len(test), "test texts", flush=True)
model = AutoModelForCausalLM.from_pretrained(NAME, dtype=getattr(torch, KIND), device_map="balanced")  # one T4 is too small (trial of Dec 27)


@torch.no_grad()
def write(name, rows=test):
    model.eval()
    model.config.use_cache = True
    with open(W + name, "w", encoding="utf-8") as w:
        for i in range(0, len(rows), 8):
            part = rows[i : i + 8]
            x = tok([ask(r["messages"]) for r in part], return_tensors="pt", padding=True, add_special_tokens=False).to(0)
            with torch.autocast("cuda", dtype=getattr(torch, KIND)):
                y = model.generate(**x, max_new_tokens=450, do_sample=False, pad_token_id=tok.pad_token_id)
            for r, z in zip(part, y, strict=True):
                row = json.dumps({"id": r["id"], "text": tok.decode(z[x["input_ids"].shape[1] :], skip_special_tokens=True).strip()})
                w.write(row + "\n")
                print("ROW" + name + row, flush=True)  # the log can be read from outside when the file cannot


if os.environ.get("ONLY") == "untrained":  # a run of its own beside the teacher: the model as it is writes the test texts
    write("written_untrained.jsonl")
    print("done", flush=True)
    sys.exit()
t0 = time.time()
write("smoke.jsonl", test[:8])  # shows early whether the writing works and how long it takes
print("8 texts:", round((time.time() - t0) / 60, 1), "minutes", flush=True)
model.config.use_cache = False
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(r=RANK, lora_alpha=RANK, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"))
weights = [p for p in model.parameters() if p.requires_grad]
for p in weights:
    p.data = p.data.float()
opt = torch.optim.AdamW(weights, lr=RATE, weight_decay=0.01)
scaler = torch.amp.GradScaler("cuda", enabled=KIND == "float16")
steps = EPOCHS * math.ceil(len(train) / GROUP)
plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 10) * max(0.05, 0.5 * (1 + math.cos(math.pi * s / steps))))


def loss_of(x, y):
    with torch.autocast("cuda", dtype=getattr(torch, KIND)):
        return model(input_ids=x.to(0), labels=y.to(0)).loss


@torch.no_grad()
def validation():
    model.eval()
    v = [float(loss_of(*b)) for b in valid]
    model.train()
    return sum(v) / len(v)


log, best, t0 = [{"epoch": 0, "validation": validation()}], 9e9, time.time()
print(log[-1], flush=True)
for e in range(1, EPOCHS + 1):
    random.shuffle(train)
    run = []
    for i in range(0, len(train), GROUP):
        part = train[i : i + GROUP]
        for b in part:
            v = loss_of(*b)
            run.append(float(v))
            scaler.scale(v / len(part)).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(weights, 1.0)
        scaler.step(opt)
        scaler.update()
        plan.step()
        opt.zero_grad()
    log.append({"epoch": e, "training": sum(run) / len(run), "validation": validation(), "minutes": round((time.time() - t0) / 60, 1)})
    print(log[-1], flush=True)
    if not math.isfinite(log[-1]["training"]):
        raise SystemExit("the loss is no number: try KIND=bfloat16")
    if log[-1]["validation"] < best:  # the epoch that does best on dams it has not seen is the one that is kept
        best = log[-1]["validation"]
        model.save_pretrained(W + "adapter")
json.dump({"log": log, "aside": sorted(aside)}, open(W + "log.json", "w"), indent=1)
from peft import PeftModel  # noqa: E402

model.gradient_checkpointing_disable()
model = PeftModel.from_pretrained(model.unload(), W + "adapter")
write("written_trained.jsonl")
print("trained texts are written", flush=True)
if os.environ.get("AGAIN", "0") == "0":  # the untrained model has written its texts in a run with ONLY=untrained
    print("done", flush=True)
    sys.exit()
model = model.unload()  # the model as it was, for the comparison
write("written_untrained.jsonl")
print("done", flush=True)

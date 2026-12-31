#!/usr/bin/env python3
"""叠块代码对照实验。
三组同初始化/同token量/同批序/同歩数:
 A stacked   : 原初代码逐块叠加,每条样本=到当前块为止的全部代码(紧密结合)
 B shuffled  : 与A完全相同的代码块,但拆开打散独立呈现(隔离'叠'本身的作用)
 C ordinary  : 三合一普通语料 train.bin 切片
评测(共同尺子): 留出叠块链loss / 题库答案loss / val.bin loss / 答题语法通过率
"""
import json, random, sys, time
from pathlib import Path
import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(Path.home() / "workspace/boone-merged-model"))
from model import CodeGPT
from questions import QUESTIONS

ROOT = Path(__file__).parent
MERGED = Path.home() / "workspace/boone-merged-model"
torch.set_num_threads(2)
CFG = dict(vocab=8192, d=128, layers=3, heads=4, ctx=128)
STEPS, BATCH, LR = 80, 4, 3e-3
STREAM_TOKENS = 240_000

# ---------- 叠块语料生成:3种链型,每链8块,后块必须用前块 ----------
def chain_numeric(rng, tag):
    name = rng.choice(["scores", "prices", "ages", "weights", "counts", "points", "sizes", "levels"]) + tag
    vals = ", ".join(str(rng.randint(3, 99)) for _ in range(rng.randint(4, 7)))
    extra = rng.randint(3, 99)
    return [
        f"# data {tag}\n{name} = [{vals}]\nprint({name})\n",
        f"def total_{tag}(items):\n    return sum(items)\n",
        f"def average_{tag}(items):\n    return total_{tag}(items) / len(items)\n",
        f"def above_{tag}(items):\n    avg = average_{tag}(items)\n    return [x for x in items if x > avg]\n",
        f"def report_{tag}(items):\n    print('count', len(items))\n    print('average', average_{tag}(items))\n    print('above', above_{tag}(items))\n",
        f"class Tracker{tag}:\n    def __init__(self, items):\n        self.items = list(items)\n    def add(self, x):\n        self.items.append(x)\n    def show(self):\n        report_{tag}(self.items)\n",
        f"def main_{tag}():\n    tracker = Tracker{tag}({name})\n    tracker.add({extra})\n    tracker.show()\n",
        f"if __name__ == '__main__':\n    main_{tag}()\n",
    ]

def chain_text(rng, tag):
    name = rng.choice(["text", "words_text", "note", "message", "story"]) + tag
    words = rng.sample(["apple", "river", "code", "music", "stone", "light", "book", "wind",
                        "star", "road", "tree", "song", "moon", "fire", "rain", "snow"], 6)
    extra = rng.choice(["extra", "new", "more", "plus"])
    return [
        f"# text {tag}\n{name} = '{' '.join(words)}'\nprint({name})\n",
        f"def split_{tag}(s):\n    return s.split()\n",
        f"def count_{tag}(s):\n    return len(split_{tag}(s))\n",
        f"def unique_{tag}(s):\n    return sorted(set(split_{tag}(s)))\n",
        f"def longest_{tag}(s):\n    return max(split_{tag}(s), key=len)\n",
        f"def report_{tag}(s):\n    print('count', count_{tag}(s))\n    print('unique', unique_{tag}(s))\n    print('longest', longest_{tag}(s))\n",
        f"class Note{tag}:\n    def __init__(self, s):\n        self.s = s\n    def add(self, w):\n        self.s = self.s + ' ' + w\n    def show(self):\n        report_{tag}(self.s)\n",
        f"def main_{tag}():\n    note = Note{tag}({name})\n    note.add('{extra}')\n    note.show()\n\nif __name__ == '__main__':\n    main_{tag}()\n",
    ]

def chain_dict(rng, tag):
    name = rng.choice(["stock", "inventory", "items_map", "shelf"]) + tag
    keys = rng.sample(["pen", "cup", "box", "key", "bag", "hat", "toy", "map"], 4)
    pairs = ", ".join(f"'{k}': {rng.randint(1, 50)}" for k in keys)
    new_key = rng.choice(["new", "extra", "plus"])
    return [
        f"# stock {tag}\n{name} = {{{pairs}}}\nprint({name})\n",
        f"def add_{tag}(d, key, n):\n    d[key] = d.get(key, 0) + n\n    return d\n",
        f"def total_{tag}(d):\n    return sum(d.values())\n",
        f"def biggest_{tag}(d):\n    return max(d, key=d.get)\n",
        f"def report_{tag}(d):\n    print('kinds', len(d))\n    print('total', total_{tag}(d))\n    print('biggest', biggest_{tag}(d))\n",
        f"class Store{tag}:\n    def __init__(self, d):\n        self.d = dict(d)\n    def add(self, key, n):\n        add_{tag}(self.d, key, n)\n    def show(self):\n        report_{tag}(self.d)\n",
        f"def main_{tag}():\n    store = Store{tag}({name})\n    store.add('{new_key}', {rng.randint(1, 20)})\n    store.show()\n",
        f"if __name__ == '__main__':\n    main_{tag}()\n",
    ]

BUILDERS = [chain_numeric, chain_text, chain_dict]

def make_chains(n_per_type, seed, tag_prefix):
    rng = random.Random(seed)
    chains = []
    for bi, builder in enumerate(BUILDERS):
        for i in range(n_per_type):
            chains.append(builder(rng, f"{tag_prefix}{bi}_{i}"))
    rng.shuffle(chains)
    return chains

def stacked_samples(chains):
    """每条样本 = 原初+...当前块 的全部代码(叠)。"""
    out = []
    for blocks in chains:
        for k in range(1, len(blocks) + 1):
            out.append("\n".join(blocks[:k]))
    return out

def shuffled_samples(chains, seed=99):
    """同一批块,拆开打散,每块独立。"""
    blocks = [b for chain in chains for b in chain]
    random.Random(seed).shuffle(blocks)
    return blocks

# ---------- token 流 ----------
tok = Tokenizer.from_file(str(MERGED / "data/tokenizer.json"))

def to_stream(texts, target=STREAM_TOKENS):
    ids = []
    for t in texts:
        ids.extend(tok.encode(t + "\n\n").ids)
    reps = []
    while len(reps) < target:
        reps.extend(ids)
    return torch.tensor(reps[:target], dtype=torch.long), len(ids)

def ordinary_stream(target=STREAM_TOKENS):
    raw = (MERGED / "data/train.bin").read_bytes()
    data = torch.frombuffer(bytearray(raw), dtype=torch.int16).long()
    start = 1_000_000
    return data[start:start + target].clone()

# ---------- 评测 ----------
@torch.no_grad()
def text_loss(model, texts):
    model.eval(); tot, cnt = 0.0, 0
    for t in texts:
        ids = tok.encode(t).ids[:CFG["ctx"] + 1]
        if len(ids) < 8:
            continue
        x = torch.tensor([ids[:-1]]); y = torch.tensor([ids[1:]])
        _, loss = model(x, y)
        tot += loss.item() * (len(ids) - 1); cnt += len(ids) - 1
    return round(tot / max(cnt, 1), 4)

@torch.no_grad()
def bin_loss(model, name, n_chunks=20):
    data = torch.frombuffer(bytearray((MERGED / "data" / name).read_bytes()), dtype=torch.int16).long()
    model.eval(); losses = []
    gen = torch.Generator().manual_seed(1234)
    for _ in range(n_chunks):
        i = torch.randint(len(data) - CFG["ctx"] - 1, (1,), generator=gen).item()
        x = data[i:i + CFG["ctx"]].unsqueeze(0); y = data[i + 1:i + 1 + CFG["ctx"]].unsqueeze(0)
        _, loss = model(x, y); losses.append(loss.item())
    return round(sum(losses) / len(losses), 4)

@torch.no_grad()
def syntax_rate(model, n_q=10, max_new=30):
    model.eval(); ok = 0; samples = []
    for q_text, starter, answer, keyword in QUESTIONS[:n_q]:
        prompt = f"# 题目:{q_text}\n{starter}"
        ids = torch.tensor([tok.encode(prompt).ids])
        out = model.generate(ids.clone(), max_new=max_new, temp=0.01, top_k=1)
        text = tok.decode(out[0].tolist())
        try:
            compile(text, "<ans>", "exec"); ok += 1; passed = True
        except SyntaxError:
            passed = False
        samples.append({"q": q_text, "syntax_ok": passed, "sample": text[:200]})
    return ok, n_q, samples

# ---------- 训练一组 ----------
def train_arm(name, stream, eval_sets):
    torch.manual_seed(42)  # 三组同初始化
    model = CodeGPT(**CFG)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.01)
    gen = torch.Generator().manual_seed(777)  # 三组同批序
    losses = []; t0 = time.time()
    for step in range(1, STEPS + 1):
        ix = torch.randint(len(stream) - CFG["ctx"] - 1, (BATCH,), generator=gen)
        x = torch.stack([stream[i:i + CFG["ctx"]] for i in ix])
        y = torch.stack([stream[i + 1:i + 1 + CFG["ctx"]] for i in ix])
        model.train()
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(loss.item())
        if step % 50 == 0:
            print(f"[{name}] step {step}/{STEPS} loss {sum(losses[-20:])/len(losses[-20:]):.4f} "
                  f"elapsed {time.time()-t0:.0f}s", flush=True)
    train_sec = time.time() - t0
    ok, n_q, samples = syntax_rate(model)
    result = {
        "arm": name,
        "train_loss_first20": round(sum(losses[:20]) / 20, 4),
        "train_loss_last20": round(sum(losses[-20:]) / 20, 4),
        "heldout_stacked_loss": text_loss(model, eval_sets["heldout_final"]),
        "questions_answer_loss": text_loss(model, eval_sets["answers"]),
        "val_bin_loss": bin_loss(model, "val.bin"),
        "syntax_ok": f"{ok}/{n_q}",
        "train_sec": round(train_sec, 1),
        "samples": samples[:3],
    }
    print(json.dumps({k: v for k, v in result.items() if k != "samples"}, ensure_ascii=False), flush=True)
    del model, opt
    return result

def main():
    train_chains = make_chains(27, seed=20261231, tag_prefix="a")   # 81链
    held_chains = make_chains(4, seed=555, tag_prefix="z")           # 12链留出
    s_samples = stacked_samples(train_chains)
    b_samples = shuffled_samples(train_chains)
    print(f"chains={len(train_chains)} stacked_samples={len(s_samples)} blocks={len(b_samples)}", flush=True)
    (ROOT / "stacked_corpus_sample.txt").write_text(
        "\n\n===== 样本(叠到第8块) =====\n\n".join(s_samples[7::8][:3]), encoding="utf-8")

    s_stream, s_raw = to_stream(s_samples)
    b_stream, b_raw = to_stream(b_samples)
    o_stream = ordinary_stream()
    print(f"raw_tokens stacked={s_raw} shuffled_blocks={b_raw} stream_each={STREAM_TOKENS}", flush=True)

    eval_sets = {
        "heldout_final": ["\n".join(c) for c in held_chains],
        "answers": [f"# 题目:{q}\n{a}" for q, _, a, _ in QUESTIONS],
    }
    # 未训练基线(同初始化)先测一遍
    torch.manual_seed(42)
    base = CodeGPT(**CFG)
    print(f"params={base.count()}", flush=True)
    baseline = {
        "arm": "baseline_untrained",
        "heldout_stacked_loss": text_loss(base, eval_sets["heldout_final"]),
        "questions_answer_loss": text_loss(base, eval_sets["answers"]),
        "val_bin_loss": bin_loss(base, "val.bin"),
    }
    ok, n_q, _ = syntax_rate(base); baseline["syntax_ok"] = f"{ok}/{n_q}"
    print(json.dumps(baseline, ensure_ascii=False), flush=True)
    del base

    results = [baseline]
    for name, stream in [("A_stacked", s_stream), ("B_shuffled_same_blocks", b_stream),
                         ("C_ordinary_corpus", o_stream)]:
        results.append(train_arm(name, stream, eval_sets))

    meta = {"cfg": CFG, "steps": STEPS, "batch": BATCH, "lr": LR,
            "tokens_seen_per_arm": STEPS * BATCH * CFG["ctx"],
            "chains": len(train_chains), "stacked_samples": len(s_samples),
            "raw_tokens": {"stacked": s_raw, "shuffled_blocks": b_raw},
            "note": "三合一在跑占CPU/内存,故用同架构缩小版约1.7M参数、80步对照(用户催后缩小);结论只对小规模成立"}
    (ROOT / "results.json").write_text(
        json.dumps({"meta": meta, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE", flush=True)

if __name__ == "__main__":
    main()

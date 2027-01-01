"""三条结合:三合一(核心) + 每秒增加一个随机模型 + 叠码技术 + 联网搜索学习。
- 每1秒:全新随机小模型(d128)加入,两题续写,语法片段进池并与旧片段叠组合验对,
  参数累积平均成叠合模型;新模型同时联网搜一轮(与5000实验同机制,计数合并)。
- 每30个新模型:三合一跑一轮 = 代码语料训练 + Boone出题纠正 + 自己续写搜索词
  联网搜学 + 叠码训练(池中片段叠成的代码链喂三合一)。
机制如实:抽词/搜索/训练/叠组合由harness执行,模型本身不决定搜什么。
STOP文件停;三合一checkpoint存回原处,日志同时写 unified.log 与 merged.log。"""
import json, os, re, sys, time, urllib.parse, urllib.request
import torch
from model import CodeGPT
from questions import QUESTIONS
from tokenizers import Tokenizer
import ast
PROMPTS = {
    "square": ("def square(x):\n    return ", {"x": 3}, 9, {"x": 5}, 25),
    "add":    ("def add(a, b):\n    return ", {"a": 2, "b": 3}, 5, {"a": 10, "b": 7}, 17),
}
ALLOWED = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Name, ast.Load,
           ast.Constant, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv,
           ast.Mod, ast.Pow, ast.USub, ast.UAdd, ast.Call)
def _eval(expr, env):
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED): raise ValueError(type(node).__name__)
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in ("pow","abs","min","max")):
            raise ValueError("call")
        if isinstance(node, ast.Name) and node.id not in env and node.id not in ("pow","abs","min","max"):
            raise ValueError("name")
    return eval(compile(tree, "<expr>", "eval"),
                {"__builtins__": {}, "pow": pow, "abs": abs, "min": min, "max": max}, dict(env))
def judge(pname, completion):
    prompt, env1, want1, env2, want2 = PROMPTS[pname]
    expr = completion.split("\n")[0].split("#")[0].strip()
    r = {"expr": expr, "compiles": False, "correct": False}
    if not expr: return r
    try:
        compile(prompt + expr + "\n", "<s>", "exec"); r["compiles"] = True
    except SyntaxError:
        return r
    try:
        if _eval(expr, env1) == want1 and _eval(expr, env2) == want2: r["correct"] = True
    except Exception:
        pass
    return r

torch.set_num_threads(2)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ROOT = os.path.dirname(os.path.abspath(__file__))
BASE = ROOT
STATE = os.path.join(BASE, "state.json")
STOP = os.path.join(BASE, "STOP")
CFG = dict(vocab=8192, d=512, layers=8, heads=8, ctx=512)
UA = {"User-Agent": "BooneUnified/1.0 (educational experiment)"}
tok = Tokenizer.from_file(f"{ROOT}/data/tokenizer.json")

def log(msg):
    print(msg, flush=True)

def search_wiki(query):
    def api(params):
        url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode("utf-8"))
    d = api({"action":"query","list":"search","srsearch":query,"srlimit":1,"format":"json"})
    hits = d.get("query",{}).get("search",[])
    if not hits: return None, ""
    title = hits[0]["title"]
    d2 = api({"action":"query","prop":"extracts","explaintext":1,"exintro":1,"titles":title,"format":"json"})
    text = ""
    for pg in d2.get("query",{}).get("pages",{}).values():
        text = pg.get("extract","") or ""
    return title, text[:6000]

def gen(model, prompt, max_new=16, temp=1.0):
    dev = next(model.parameters()).device
    ids = torch.tensor([tok.encode(prompt).ids], device=dev)
    with torch.no_grad():
        out = model.generate(ids, max_new=max_new, temp=temp, top_k=40)
    return tok.decode(out[0, ids.shape[1]:].tolist())

def train_text(model, opt, gen_, text, steps, seq=256, batch=2):
    ids = tok.encode(text).ids
    if len(ids) < seq + 1:
        ids = (ids * ((seq+1)//max(len(ids),1)+1))[:seq*4]
    model.train(); first = last = None
    for _ in range(steps):
        starts = torch.randint(0, len(ids)-seq-1, (batch,), generator=gen_)
        dev = next(model.parameters()).device
        x = torch.stack([torch.tensor(ids[i:i+seq]) for i in starts]).long().to(dev)
        y = torch.stack([torch.tensor(ids[i+1:i+seq+1]) for i in starts]).long().to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if first is None: first = round(loss.item(),4)
        last = round(loss.item(),4)
    return first, last

def main():
    st = {"models":0,"syntax":0,"correct":0,"combos":0,"combo_correct":0,
          "pool":{"square":[],"add":[]},"search_hit":0,"search_trained":0,
          "avg_tests":0,"avg_syntax":0,"avg_correct":0,"seed0":300000,"merged_gen":0,"merged_syntax":0,"cross_combos":0,"cross_correct":0}
    if os.path.exists(STATE):
        st.update(json.load(open(STATE)))
    # 三合一本体
    train = torch.frombuffer(bytearray(open(f"{ROOT}/data/train.bin","rb").read()), dtype=torch.int16)
    merged = CodeGPT(**CFG).to(DEVICE)
    opt = torch.optim.AdamW(merged.parameters(), lr=6e-4, betas=(0.9,0.95), weight_decay=0.1)
    os.makedirs(f"{ROOT}/checkpoints", exist_ok=True)
    ckpt = f"{ROOT}/checkpoints/ckpt.pt"
    if os.path.exists(ckpt):
        s = torch.load(ckpt, map_location="cpu", weights_only=False)
        merged.load_state_dict(s["model"]); opt.load_state_dict(s["opt"])
        step, rnd, learned = s["step"], s["round"], s["learned"]
        log(f"resumed checkpoint round={rnd} step={step}")
    else:
        step = rnd = learned = 0
        log("fresh merged core, no checkpoint")
    log(f"device={DEVICE} gpu={torch.cuda.get_device_name(0) if DEVICE=='cuda' else 'none'}")
    gen_ = torch.Generator().manual_seed(999+step)
    qi = step % len(QUESTIONS)
    avg = None; avg_n = 0
    log(f"unified start merged round={rnd} step={step} models={st['models']}")
    while not os.path.exists(STOP):
        t0 = time.time(); i = st["models"]
        # --- 每秒增加一个随机模型 ---
        torch.manual_seed(st["seed0"] + i)
        small = CodeGPT(vocab=8192, d=128, layers=3, heads=4, ctx=128); small.eval()
        sd = small.state_dict()
        if avg is None:
            avg = {k: v.float().clone() for k, v in sd.items()}; avg_n = 1
        else:
            avg_n += 1
            for k in avg: avg[k] += (sd[k].float() - avg[k]) / avg_n
        for pname, (prompt, *_r) in PROMPTS.items():
            j = judge(pname, gen(small, prompt))
            if j["compiles"] and j["expr"]:
                st["syntax"] += 1
                for old in st["pool"][pname][-50:]:
                    for op in ("+","-","*"):
                        cj = judge(pname, f"({old}){op}({j['expr']})")
                        st["combos"] += 1; st["combo_correct"] += int(cj["correct"])
                st["pool"][pname].append(j["expr"])
            if j["correct"]:
                st["correct"] += 1; log(f"CORRECT model={i} {pname} {j['expr']!r}")
        # 新模型联网搜一轮(5000实验机制并入)
        try:
            scont = gen(small, "search:")
            words = re.findall(r"[A-Za-z][A-Za-z\-]{2,}", scont)
            if words:
                title, text = search_wiki(" ".join(words[:3]))
                if title and len(text) > 200:
                    st["search_hit"] += 1
                    sopt = torch.optim.AdamW(small.parameters(), lr=1e-3)
                    train_text(small, sopt, gen_, text, steps=5, seq=128, batch=2)
                    st["search_trained"] += 1
        except Exception:
            pass
        del small
        st["models"] += 1
        pool_n = len(st["pool"]["square"]) + len(st["pool"]["add"])
        log(f"tick models={st['models']} pool={pool_n} combos={st['combos']} "
            f"search_hit={st['search_hit']} merged_round={rnd}")
        # --- 每30个新模型:三合一跑一轮(语料+生产代码+搜学+叠码喂训;无题目无答对率) ---
        if st["models"] % 30 == 0:
            rnd += 1; losses = []
            merged.train()
            for _ in range(20):
                ix = torch.randint(len(train)-CFG["ctx"]-1, (8,), generator=gen_)
                x = torch.stack([train[j:j+CFG["ctx"]] for j in ix]).long().to(DEVICE)
                y = torch.stack([train[j+1:j+1+CFG["ctx"]] for j in ix]).long().to(DEVICE)
                with torch.autocast(DEVICE, dtype=torch.bfloat16):
                    _, loss = merged(x, y)
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(merged.parameters(), 1.0); opt.step()
                step += 1; losses.append(loss.item())
            # 三合一自己搜学
            sq = stitle = None; sl1 = sl2 = None
            try:
                merged.eval()
                scont = gen(merged, "search:", temp=0.8)
                words = re.findall(r"[A-Za-z][A-Za-z\-]{2,}", scont)
                if words:
                    sq = " ".join(words[:3]); stitle, text = search_wiki(sq)
                    if stitle and len(text) > 200:
                        sl1, sl2 = train_text(merged, opt, gen_, text, steps=5)
                        step += 5
            except Exception as e:
                stitle = f"ERR {type(e).__name__}"
            # 叠合模型测两题
            if avg is not None:
                am = CodeGPT(vocab=8192, d=128, layers=3, heads=4, ctx=128)
                am.load_state_dict({k: v.to(sd[k].dtype) for k, v in avg.items()}); am.eval()
                for pname, (pr, *_r) in PROMPTS.items():
                    j = judge(pname, gen(am, pr))
                    st["avg_tests"] += 1; st["avg_syntax"] += int(j["compiles"]); st["avg_correct"] += int(j["correct"])
                del am
            # 三合一同时生产代码,并与CPU随机模型生产的片段结合叠在一起验
            merged.eval()
            cpu_pool = {k: list(v) for k, v in st["pool"].items()}
            merged_frags = []
            for k in range(10):
                pname = "square" if k % 2 == 0 else "add"
                pr = PROMPTS[pname][0]
                j = judge(pname, gen(merged, pr, max_new=16, temp=0.9))
                st["merged_gen"] = st.get("merged_gen",0) + 1
                if j["expr"]:
                    merged_frags.append((pname, j["expr"]))
                    # CPU片段 x 三合一片段 结合:逐对叠(+,-,*)验对
                    for cpu_f in cpu_pool[pname][-50:]:
                        for op in ("+","-","*"):
                            cj = judge(pname, f"({cpu_f}){op}({j['expr']})")
                            st["cross_combos"] = st.get("cross_combos",0) + 1
                            st["cross_correct"] = st.get("cross_correct",0) + int(cj["correct"])
                            st["combos"] += 1; st["combo_correct"] += int(cj["correct"])
                if j["compiles"] and j["expr"]:
                    st["merged_syntax"] = st.get("merged_syntax",0) + 1
                    for old_f in st["pool"][pname][-50:]:
                        for op in ("+","-","*"):
                            cj = judge(pname, f"({old_f}){op}({j['expr']})")
                            st["combos"] += 1; st["combo_correct"] += int(cj["correct"])
                    st["pool"][pname].append(j["expr"])
                if j["correct"]:
                    st["correct"] += 1; log(f"CORRECT merged {pname} {j['expr']!r}")
            pool_n = len(st["pool"]["square"]) + len(st["pool"]["add"])
            # 叠码喂训:池中片段叠成代码链
            stack_loss = None
            frags = st["pool"]["square"][-10:] + st["pool"]["add"][-10:]
            # CPU生产与三合一生产结合成一条叠链(交替叠块)
            combo_frags = []
            cpu_all = cpu_pool["square"][-5:] + cpu_pool["add"][-5:]
            for idx in range(max(len(cpu_all), len(merged_frags))):
                if idx < len(cpu_all): combo_frags.append(cpu_all[idx])
                if idx < len(merged_frags): combo_frags.append(merged_frags[idx][1])
            if combo_frags:
                frags = combo_frags[-20:]
            if frags:
                chain = "# 叠块代码:逐块叠加\n"
                for n, f in enumerate(frags):
                    chain += f"def block_{n}(x):\n    return ({f})\n"
                    if n: chain += f"def stack_{n}(x):\n    return block_{n}(x) + stack_{n-1}(x) if False else block_{n}(x)\n"
                stack_loss, _ = train_text(merged, opt, gen_, chain*4, steps=3, seq=256, batch=1)
                step += 3
            rec_loss = round(sum(losses)/len(losses),4)
            line = (f"round {rnd} step {step} loss {rec_loss} "
                    f"search={sq!r}->{stitle!r} sloss={sl1}->{sl2} stack_loss={stack_loss} "
                    f"models={st['models']} pool={pool_n} combos={st['combos']} mgen={st.get('merged_gen',0)} msyn={st.get('merged_syntax',0)} cross={st.get('cross_combos',0)}")
            log(line)
            with open(f"{ROOT}/merged.log", "a") as f: f.write(line + "\n")
            with open(f"{ROOT}/study_log.jsonl", "a") as f:
                f.write(json.dumps({"round":rnd,"step":step,"loss":rec_loss,
                    "search_query":sq,"search_title":stitle,"search_loss_first":sl1,"search_loss_last":sl2,
                    "stack_loss":stack_loss,"models":st["models"],"pool":pool_n,
                    "combos":st["combos"],"cross":st.get("cross_combos",0)}, ensure_ascii=False)+"\n")
            torch.save({"model":{k:v.cpu() for k,v in merged.state_dict().items()},"opt":opt.state_dict(),"step":step,
                        "round":rnd,"learned":learned,"cfg":CFG}, ckpt)
            tmp = STATE + ".tmp"
            with open(tmp,"w") as f: json.dump(st, f, ensure_ascii=False)
            os.replace(tmp, STATE)
        dt = time.time() - t0
        if dt < 1.0: time.sleep(1.0 - dt)
    torch.save({"model":{k:v.cpu() for k,v in merged.state_dict().items()},"opt":opt.state_dict(),"step":step,
                "round":rnd,"learned":learned,"cfg":CFG}, ckpt)
    log(f"unified stopped merged_round={rnd} step={step} models={st['models']} pool={len(st['pool']['square'])+len(st['pool']['add'])}")

if __name__ == "__main__":
    main()

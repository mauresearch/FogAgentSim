"""FogAgentSim testbed: real measurements of KV-state movement on your own GPU.

Run this file in Spyder (F5) after editing the SETTINGS block below.
It needs only the Python standard library (+ numpy and matplotlib, which Anaconda has),
the official llama.cpp server program (llama-server.exe) and the GGUF models that
Ollama has already downloaded (no new model download).

Experiments, for every model in MODELS:
  E1  prefill time vs. context length            -> validates p(L) = a*L + b of the simulator
  E2  decode speed                               -> tokens/s per request
  E3  KV-state save / restore (slot files)       -> KV bytes per token (kappa), save/restore speed
  E4  composed-state correctness                 -> a state made of a copied prefix + a recomputed
                                                    suffix gives exactly the same next tokens
                                                    (the property TWM and ctHO rely on)
  E5  transfer over an emulated link             -> rate-limited loopback TCP at 0.3 .. 10 Gbps,
                                                    then the received state is restored and checked

Output: folder testbed_results/ and the archive testbed_results.zip (send this zip back).
"""
import json
import math
import os
import random
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request

# ============================== SETTINGS ==============================
# Path of the llama-server executable (llama.cpp, CUDA build). Resolved in this order:
# the LLAMA_SERVER environment variable, the llama-server found on PATH, or this default.
LLAMA_SERVER = (os.environ.get("LLAMA_SERVER") or shutil.which("llama-server")
                or shutil.which("llama-server.exe") or r"C:\llama.cpp\llama-server.exe")

# Ollama model names and the context size used for each (7B: 8192 fits a 6 GB GPU)
MODELS = [
    ("qwen2.5:7b", 8192),
    ("qwen2.5:3b", 16384),
    ("qwen2.5:1.5b", 16384),
]

# Folder of Ollama models; None = automatic (%USERPROFILE%\.ollama\models or OLLAMA_MODELS)
OLLAMA_MODELS_DIR = None

PORT = 8089
OUT = "testbed_results"
QUICK = False          # True = fewer repetitions (about 3x faster, for a first try)
RUN_ONLY = None        # None = all experiments; e.g. ["E4", "E5"] to repeat only those
# ======================================================================

HERE = os.path.dirname(os.path.abspath(__file__))
REPS = 1 if QUICK else 3
LOG = None


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    if LOG:
        LOG.write(s + "\n")
        LOG.flush()


# ------------------------------------------------------------------ Ollama
def ollama_dir():
    if OLLAMA_MODELS_DIR:
        return OLLAMA_MODELS_DIR
    if os.environ.get("OLLAMA_MODELS"):
        return os.environ["OLLAMA_MODELS"]
    return os.path.join(os.path.expanduser("~"), ".ollama", "models")


def find_gguf(name):
    """Resolve an Ollama model name (e.g. 'qwen2.5:7b') to its GGUF blob file."""
    if os.path.isfile(name):
        return name
    repo, _, tag = name.partition(":")
    tag = tag or "latest"
    if "/" not in repo:
        repo = "library/" + repo
    root = ollama_dir()
    man = os.path.join(root, "manifests", "registry.ollama.ai", *repo.split("/"), tag)
    if not os.path.exists(man):
        raise FileNotFoundError(f"Ollama manifest not found: {man}")
    with open(man) as f:
        m = json.load(f)
    for layer in m.get("layers", []):
        if layer.get("mediaType", "").endswith("image.model"):
            dig = layer["digest"].replace(":", "-")
            p = os.path.join(root, "blobs", dig)
            if os.path.exists(p):
                return p
            raise FileNotFoundError(f"model blob missing: {p}")
    raise RuntimeError(f"no model layer in {man}")


# ------------------------------------------------------------------ server
def http(method, path, body=None, timeout=600):
    url = f"http://127.0.0.1:{PORT}{path}"
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            txt = r.read().decode()
            return r.status, (json.loads(txt) if txt.strip() else {})
    except urllib.error.HTTPError as e:
        txt = e.read().decode(errors="replace")
        try:
            return e.code, json.loads(txt)
        except ValueError:
            return e.code, {"error": txt}


def server_cmd(gguf, ctx, slotdir, variant):
    exe = LLAMA_SERVER
    base = [sys.executable, exe] if exe.endswith(".py") else [exe]
    cmd = base + ["-m", gguf, "-c", str(ctx), "-ngl", "99", "-np", "1", "--slot-save-path", slotdir,
                  "--host", "127.0.0.1", "--port", str(PORT), "-b", "2048", "-ub", "512"]
    if variant == 0:
        cmd += ["--cache-ram", "0", "--no-webui"]     # newer builds: no host-RAM prompt cache
    elif variant == 1:
        cmd += ["--no-webui"]
    return cmd


class Server:
    def __init__(self, gguf, ctx, slotdir, logpath):
        self.proc = None
        last = ""
        for variant in (0, 1, 2):
            cmd = server_cmd(gguf, ctx, slotdir, variant)
            log("starting:", " ".join(cmd))
            self.logf = open(logpath, "a", encoding="utf-8", errors="replace")
            self.proc = subprocess.Popen(cmd, stdout=self.logf, stderr=subprocess.STDOUT)
            t0 = time.time()
            while time.time() - t0 < 600:
                if self.proc.poll() is not None:
                    break
                try:
                    code, _ = http("GET", "/health", timeout=5)
                    if code == 200:
                        self.variant = variant
                        log(f"server ready after {time.time() - t0:.0f} s (flags variant {variant})")
                        return
                except (urllib.error.URLError, ConnectionError, socket.timeout, OSError):
                    pass
                time.sleep(1.0)
            self.stop()
            with open(logpath, encoding="utf-8", errors="replace") as f:
                last = f.read()[-1500:]
            log("server did not start with these flags; trying fewer flags ...")
        raise RuntimeError("llama-server failed to start. Last log lines:\n" + last)

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        try:
            self.logf.close()
        except Exception:
            pass


def slot_action(action, filename=None):
    body = {"filename": filename} if filename else {}
    t0 = time.perf_counter()
    code, j = http("POST", f"/slots/0?action={action}", body)
    wall = time.perf_counter() - t0
    if code == 404:   # some builds only expose the /v1 prefix
        t0 = time.perf_counter()
        code, j = http("POST", f"/v1/slots/0?action={action}", body)
        wall = time.perf_counter() - t0
    if code != 200:
        raise RuntimeError(f"slot {action} failed ({code}): {j}")
    j["_wall_s"] = wall
    return j


def first_probs(j):
    """Next-token distribution right after the prompt (top-n), as {token: prob}."""
    cp = j.get("completion_probabilities") or []
    if not cp:
        return {}
    e = cp[0]
    out = {}
    for x in e.get("top_logprobs") or []:
        out[str(x.get("id", x.get("token")))] = math.exp(x["logprob"])
    for x in e.get("top_probs") or []:
        out[str(x.get("id", x.get("token")))] = x["prob"]
    for x in e.get("probs") or []:
        out[str(x.get("tok_str"))] = x["prob"]
    return out


def prob_diff(p, q):
    keys = set(p) | set(q)
    return max((abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys), default=None)


def complete(tokens, n_predict, cache_prompt, n_probs=0):
    body = {"prompt": tokens, "n_predict": n_predict, "cache_prompt": cache_prompt, "id_slot": 0,
            "temperature": 0.0, "top_k": 1, "seed": 1, "return_tokens": True, "stream": False}
    if n_probs:
        body.update(n_probs=n_probs, post_sampling_probs=False)
    t0 = time.perf_counter()
    code, j = http("POST", "/completion", body)
    wall = time.perf_counter() - t0
    if code != 200:
        raise RuntimeError(f"completion failed ({code}): {str(j)[:500]}")
    tm = j.get("timings", {})
    return {"prompt_n": tm.get("prompt_n", j.get("tokens_evaluated")), "prompt_ms": tm.get("prompt_ms"),
            "predicted_n": tm.get("predicted_n"), "predicted_per_second": tm.get("predicted_per_second"),
            "tokens": j.get("tokens"), "content": j.get("content", ""), "wall_s": wall,
            "tokens_cached": j.get("tokens_cached"), "probs": first_probs(j) if n_probs else {}}


def tokenize(text):
    code, j = http("POST", "/tokenize", {"content": text, "add_special": False})
    if code != 200:
        raise RuntimeError(f"tokenize failed: {j}")
    toks = j["tokens"]
    return [t["id"] if isinstance(t, dict) else t for t in toks]


# ------------------------------------------------------------------ workload text
WORDS = ("the agent tool call result file path read write search query user request plan step next "
         "error output value list item data table row column time date route map road traffic sensor "
         "speed vehicle station network node cache memory server client token model context reply "
         "check update create delete open close start stop return true false none name type id size "
         "count total price order booking hotel flight weather city street north south east west near "
         "function argument option config status code message log line test pass fail retry wait done "
         "because however therefore while after before since until unless although whether").split()


def agent_text(seed, n_words):
    """Deterministic agent-like context: tool schemas, reasoning, tool calls and JSON results."""
    rng = random.Random(seed)
    parts = ['You are a vehicle assistant agent. Tools: [{"name":"search","args":{"q":"str"}},'
             '{"name":"route","args":{"from":"str","to":"str"}},{"name":"read_sensor","args":{"id":"int"}}]\n']
    n = 0
    while n < n_words:
        k = rng.randint(20, 60)
        thought = " ".join(rng.choice(WORDS) for _ in range(k))
        parts.append(f"Thought: {thought}.\nAction: {rng.choice(['search', 'route', 'read_sensor'])}"
                     f'({{"q": "{rng.choice(WORDS)} {rng.randint(1, 999)}"}})\n')
        m = rng.randint(40, 160)
        res = ", ".join(f'"{rng.choice(WORDS)}": {rng.randint(0, 9999)}' for _ in range(m // 4))
        parts.append(f"Observation: {{{res}}}\n")
        n += k + m
    return "".join(parts)


# ------------------------------------------------------------------ helpers
def linfit(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    a = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    b = my - a * mx
    ss = sum((y - my) ** 2 for y in ys)
    r2 = 1 - sum((y - (a * x + b)) ** 2 for x, y in zip(xs, ys)) / ss if ss > 0 else 1.0
    return a, b, r2


def median(v):
    v = sorted(v)
    return v[len(v) // 2] if v else math.nan


def first_mismatch(a, b):
    if a is None or b is None:
        return None
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return -1 if len(a) == len(b) else min(len(a), len(b))


# ------------------------------------------------------------------ emulated link
def send_over_link(src, dst, gbps):
    """Copy file src -> dst through a loopback TCP connection paced at `gbps` (None = unlimited)."""
    size = os.path.getsize(src)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    got = {}

    def recv():
        c, _ = srv.accept()
        n = 0
        with open(dst, "wb") as f:
            while True:
                b = c.recv(1 << 20)
                if not b:
                    break
                f.write(b)
                n += len(b)
        c.close()
        got["n"] = n
        got["t_end"] = time.perf_counter()

    th = threading.Thread(target=recv)
    th.start()
    s = socket.create_connection(("127.0.0.1", port))
    s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8 << 20)
    chunk = 1 << 20
    t0 = time.perf_counter()
    sent = 0
    with open(src, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            if gbps:
                due = t0 + sent * 8 / (gbps * 1e9)
                now = time.perf_counter()
                if due > now:
                    time.sleep(due - now)
            s.sendall(b)
            sent += len(b)
    s.shutdown(socket.SHUT_WR)
    th.join()
    s.close()
    srv.close()
    return size, got["t_end"] - t0


# ------------------------------------------------------------------ experiments
def want(tag):
    return RUN_ONLY is None or tag in RUN_ONLY


def run_model(name, ctx, root):
    mdir = os.path.join(root, name.replace(":", "_").replace("/", "_"))
    os.makedirs(mdir, exist_ok=True)
    slotdir = os.path.abspath(os.path.join(mdir, "slots"))
    os.makedirs(slotdir, exist_ok=True)
    res = {"model": name, "ctx": ctx, "errors": []}
    gguf = find_gguf(name)
    res["gguf"] = gguf
    res["gguf_GB"] = os.path.getsize(gguf) / 1e9
    log(f"\n=== {name}  ({res['gguf_GB']:.2f} GB, ctx {ctx}) ===")
    srv = Server(gguf, ctx, slotdir, os.path.join(mdir, "server_log.txt"))
    try:
        code, props = http("GET", "/props")
        res["props"] = {k: props.get(k) for k in ("build_info", "model_path", "total_slots")}
        res["props"]["n_ctx"] = (props.get("default_generation_settings") or {}).get("n_ctx")
        corpus = tokenize(agent_text(1, int(ctx * 1.1)))
        other = tokenize(agent_text(999, 4000))
        Lmax = min(len(corpus), ctx - 400)
        log(f"corpus {len(corpus)} tokens, Lmax {Lmax}")
        for _ in range(2):                                   # warm-up
            slot_action("erase")
            complete(corpus[:256], 4, False)

        if want("E1"):
        # ---- E1 prefill
            Ls = sorted({L for L in (128, 256, 512, 1024, 2048, 3072, 4096, 6144, 8192, 12288, Lmax) if L <= Lmax})
            e1 = []
            for L in Ls:
                ms = []
                for _ in range(REPS):
                    slot_action("erase")
                    r = complete(corpus[:L], 1, False)
                    ms.append(r["prompt_ms"] / 1000 if r["prompt_ms"] is not None else r["wall_s"])
                    n_eval = r["prompt_n"]
                e1.append({"L": L, "prompt_n": n_eval, "prefill_s": median(ms), "all_s": ms})
                log(f"E1 L={L:6d}  prefill {median(ms) * 1000:8.1f} ms  ({L / median(ms):7.0f} tok/s)")
            a, b, r2 = linfit([x["L"] for x in e1], [x["prefill_s"] for x in e1])
            res["E1_prefill"] = {"points": e1, "a_s_per_token": a, "b_s": b, "r2": r2, "prefill_tps": 1 / a}
            log(f"E1 fit: p(L) = {a:.3e}*L + {b:.3e}  (R2={r2:.4f}, {1 / a:.0f} tok/s)")

        if want("E2"):
        # ---- E2 decode
            e2 = []
            for L in sorted({512, min(4096, Lmax - 200)}):
                for _ in range(max(1, REPS - 1)):
                    slot_action("erase")
                    r = complete(corpus[:L], 128, False)
                    e2.append({"L": L, "tok_s": r["predicted_per_second"], "n": r["predicted_n"]})
            res["E2_decode"] = {"points": e2, "tok_s": median([x["tok_s"] for x in e2 if x["tok_s"]])}
            log(f"E2 decode {res['E2_decode']['tok_s']:.1f} tok/s")

        if want("E3"):
        # ---- E3 save / restore
            e3 = []
            for L in sorted({512, 1024, 2048, 4096, Lmax}):
                if L > Lmax:
                    continue
                for k in range(REPS):
                    slot_action("erase")
                    complete(corpus[:L], 1, True)
                    fn = f"e3_{L}_{k}.bin"
                    sv = slot_action("save", fn)
                    size = os.path.getsize(os.path.join(slotdir, fn))
                    slot_action("erase")
                    rs = slot_action("restore", fn)
                    e3.append({"L": L, "n_saved": sv.get("n_saved"), "file_bytes": size,
                               "save_ms": (sv.get("timings") or {}).get("save_ms"), "save_wall_s": sv["_wall_s"],
                               "n_restored": rs.get("n_restored"),
                               "restore_ms": (rs.get("timings") or {}).get("restore_ms"), "restore_wall_s": rs["_wall_s"]})
                    os.remove(os.path.join(slotdir, fn))
                last = e3[-1]
                log(f"E3 L={L:6d}  state {last['file_bytes'] / 1e6:8.1f} MB  save {last['save_wall_s'] * 1000:7.1f} ms"
                    f"  restore {last['restore_wall_s'] * 1000:7.1f} ms")
            ka, kb, kr2 = linfit([x["n_saved"] or x["L"] for x in e3], [x["file_bytes"] for x in e3])
            big = [x for x in e3 if x["L"] == max(y["L"] for y in e3)]
            res["E3_state"] = {"points": e3, "kv_bytes_per_token": ka, "fixed_bytes": kb, "r2": kr2,
                               "save_GBps": median([x["file_bytes"] / x["save_wall_s"] / 1e9 for x in big]),
                               "restore_GBps": median([x["file_bytes"] / x["restore_wall_s"] / 1e9 for x in big])}
            log(f"E3 fit: {ka:.0f} bytes/token (R2={kr2:.5f}); save {res['E3_state']['save_GBps']:.2f} GB/s, "
                f"restore {res['E3_state']['restore_GBps']:.2f} GB/s")

        # ---- E4 composed-state correctness
        # For each context L and copied prefix P, three ways to reach the same context:
        #   full     : one prefill of L tokens (reference)
        #   in-place : P tokens, then L-P tokens on the SAME node (same chunking as below, no copy)
        #   restored : P tokens, save -> erase -> restore (= copy to another node), then L-P tokens
        # The copy is exact if restored == in-place (bitwise). in-place vs full only measures the
        # floating-point effect of computing the context in two chunks instead of one.
        if want("E4"):
            e4 = []
            NG = 48
            NP = 10
            for L in sorted({1024, 2048, Lmax - NG - 50}):
                if L <= 0 or L > Lmax - NG:
                    continue
                slot_action("erase")
                full = complete(corpus[:L], NG, True, NP)
                slot_action("erase")
                full2 = complete(corpus[:L], NG, True, NP)
                det = full["tokens"] == full2["tokens"]
                for frac in (0.25, 0.5, 0.75):
                    P = int(frac * L)
                    slot_action("erase")
                    complete(corpus[:P], 1, True)
                    inpl = complete(corpus[:L], NG, True, NP)
                    slot_action("erase")
                    complete(corpus[:P], 1, True)               # "source node": context at tool start
                    fn = f"e4_{L}_{P}.bin"
                    slot_action("save", fn)
                    slot_action("erase")                        # "target node": empty
                    slot_action("restore", fn)                  # copied prefix
                    rest = complete(corpus[:L], NG, True, NP)   # suffix computed on top of it
                    os.remove(os.path.join(slotdir, fn))
                    row = {"L": L, "prefix": P, "recomputed": rest["prompt_n"], "expected_recomputed": L - P,
                           "restored_eq_inplace": rest["tokens"] == inpl["tokens"],
                           "restored_eq_inplace_text": rest["content"] == inpl["content"],
                           "inplace_eq_full": inpl["tokens"] == full["tokens"],
                           "first_mismatch_vs_full": first_mismatch(full["tokens"], inpl["tokens"]),
                           "maxdp_restored_vs_inplace": prob_diff(rest["probs"], inpl["probs"]),
                           "maxdp_inplace_vs_full": prob_diff(inpl["probs"], full["probs"]),
                           "full_deterministic": det}
                    e4.append(row)
                    log(f"E4 L={L:6d} P={P:6d} recomputed={rest['prompt_n']}  copy exact (restored==in-place): "
                        f"{'YES' if row['restored_eq_inplace'] else 'NO'}  | two-chunk vs one-chunk identical: "
                        f"{'YES' if row['inplace_eq_full'] else 'no (diverges at token %s)' % row['first_mismatch_vs_full']}"
                        f"  max|dp| copy={row['maxdp_restored_vs_inplace']} chunking={row['maxdp_inplace_vs_full']}")
                # negative control: a state of a different context must not be reused
                slot_action("erase")
                complete(other[:min(len(other), L // 2)], 1, True)
                slot_action("save", "neg.bin")
                slot_action("erase")
                slot_action("restore", "neg.bin")
                neg = complete(corpus[:L], 1, True)
                e4.append({"L": L, "control": "foreign state", "recomputed": neg["prompt_n"]})
                log(f"E4 control L={L}: foreign state -> recomputed {neg['prompt_n']} tokens (only the shared header is reused)")
                os.remove(os.path.join(slotdir, "neg.bin"))
            ok = [x for x in e4 if "control" not in x]
            res["E4_composed_state"] = {"trials": e4, "n": len(ok),
                                        "copy_exact": sum(1 for x in ok if x["restored_eq_inplace"]),
                                        "chunking_identical": sum(1 for x in ok if x["inplace_eq_full"])}

        # ---- E5 emulated link + validity of the received state
        if want("E5"):
            NG = 48
            L5 = max(512, Lmax - 300)
            ext = corpus[:min(len(corpus), L5 + 200)]
            slot_action("erase")
            complete(corpus[:L5], 1, True)
            inpl5 = complete(ext, NG, True, 10)              # same chunking, no copy
            slot_action("erase")
            complete(corpus[:L5], 1, True)
            slot_action("save", "e5_src.bin")
            src = os.path.join(slotdir, "e5_src.bin")
            e5 = []
            for g in (0.3, 1.0, 2.0, 4.5, 10.0, None):
                for _ in range(max(1, REPS - 1)):
                    size, dt = send_over_link(src, os.path.join(slotdir, "e5_recv.bin"), g)
                    e5.append({"gbps": g, "bytes": size, "time_s": dt,
                               "ideal_s": size * 8 / (g * 1e9) if g else None, "achieved_gbps": size * 8 / dt / 1e9})
                log(f"E5 link {g if g else 'unlimited'} Gbps: {size / 1e6:.0f} MB in {dt * 1000:.0f} ms"
                    f" (achieved {size * 8 / dt / 1e9:.2f} Gbps)")
            size, dt = send_over_link(src, os.path.join(slotdir, "e5_recv.bin"), 1.0)
            slot_action("erase")
            slot_action("restore", "e5_recv.bin")
            got5 = complete(ext, NG, True, 10)
            res["E5_link"] = {"points": e5, "state_bytes": size,
                              "received_state_valid": got5["tokens"] == inpl5["tokens"],
                              "maxdp_received_vs_inplace": prob_diff(got5["probs"], inpl5["probs"]),
                              "recomputed_after_restore": got5["prompt_n"]}
            log(f"E5 state received over the link and restored: identical to the no-copy run = "
                f"{got5['tokens'] == inpl5['tokens']} (recomputed {got5['prompt_n']} tokens)")
            for fn in ("e5_src.bin", "e5_recv.bin"):
                try:
                    os.remove(os.path.join(slotdir, fn))
                except OSError:
                    pass
    except Exception as e:
        res["errors"].append(traceback.format_exc())
        log("ERROR:", e)
        log(traceback.format_exc())
    finally:
        srv.stop()
        path = os.path.join(mdir, "results.json")
        if RUN_ONLY is not None and os.path.exists(path):      # keep the earlier experiments
            with open(path) as f:
                old = json.load(f)
            old.update({k: v for k, v in res.items() if k != "errors"})
            old["errors"] = old.get("errors", []) + res["errors"]
            res = old
        with open(path, "w") as f:
            json.dump(res, f, indent=1)
    return res


def gpu_info():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
        return r.stdout.strip()
    except Exception as e:
        return f"nvidia-smi not available ({e})"


def plots(all_res, root):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for r in all_res:
        if "E1_prefill" in r:
            p = r["E1_prefill"]
            xs = [x["L"] for x in p["points"]]
            ax[0].plot(xs, [x["prefill_s"] * 1000 for x in p["points"]], "o", label=r["model"])
            ax[0].plot(xs, [(p["a_s_per_token"] * x + p["b_s"]) * 1000 for x in xs], "-", lw=1)
        if "E3_state" in r:
            s = r["E3_state"]
            xs = [x["n_saved"] or x["L"] for x in s["points"]]
            ax[1].plot(xs, [x["file_bytes"] / 1e6 for x in s["points"]], "o", label=r["model"])
    ax[0].set_xlabel("context length (tokens)")
    ax[0].set_ylabel("prefill time (ms)")
    ax[0].legend()
    ax[1].set_xlabel("tokens in state")
    ax[1].set_ylabel("KV state size (MB)")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(root, "testbed_overview.png"), dpi=150)


def main():
    global LOG
    root = os.path.abspath(OUT)
    os.makedirs(root, exist_ok=True)
    LOG = open(os.path.join(root, "testbed_log.txt"), "a", encoding="utf-8")
    log("=" * 70, "\nFogAgentSim testbed", time.strftime("%Y-%m-%d %H:%M:%S"))
    info = {"gpu": gpu_info(), "python": sys.version, "platform": sys.platform, "llama_server": LLAMA_SERVER}
    log("GPU:", info["gpu"])
    if not os.path.exists(LLAMA_SERVER):
        log(f"llama-server not found at {LLAMA_SERVER}. Edit LLAMA_SERVER in the SETTINGS block.")
        return
    all_res = []
    for name, ctx in MODELS:
        try:
            all_res.append(run_model(name, ctx, root))
        except Exception as e:
            log(f"model {name} skipped: {e}")
            all_res.append({"model": name, "errors": [str(e)]})
    summary = {"info": info, "models": {}}
    for r in all_res:
        s = {}
        if "E1_prefill" in r:
            s.update(prefill_tps=r["E1_prefill"]["prefill_tps"], prefill_overhead_s=r["E1_prefill"]["b_s"],
                     prefill_r2=r["E1_prefill"]["r2"])
        if "E2_decode" in r:
            s["decode_req_tps"] = r["E2_decode"]["tok_s"]
        if "E3_state" in r:
            s.update(kv_bytes_per_token=r["E3_state"]["kv_bytes_per_token"], save_GBps=r["E3_state"]["save_GBps"],
                     restore_GBps=r["E3_state"]["restore_GBps"])
        if "E4_composed_state" in r:
            e = r["E4_composed_state"]
            if "copy_exact" in e:
                s["copy_exact"] = f"{e['copy_exact']}/{e['n']}"
                s["two_chunk_equals_one_chunk"] = f"{e['chunking_identical']}/{e['n']}"
            else:
                s["composed_state_identical"] = f"{e.get('identical')}/{e['n']}"
        if "E5_link" in r:
            s["received_state_valid"] = r["E5_link"]["received_state_valid"]
        s["errors"] = len(r.get("errors", []))
        summary["models"][r["model"]] = s
    with open(os.path.join(root, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    plots(all_res, root)
    log("\nSUMMARY")
    log(json.dumps(summary["models"], indent=1))
    zipbase = os.path.join(os.path.dirname(root), "testbed_results")
    LOG.close()
    LOG = None
    for r in all_res:   # do not ship slot files
        d = os.path.join(root, r["model"].replace(":", "_").replace("/", "_"), "slots")
        shutil.rmtree(d, ignore_errors=True)
    shutil.make_archive(zipbase, "zip", root)
    print(f"\nDONE. Send this file: {zipbase}.zip")


if __name__ == "__main__":
    main()

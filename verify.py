"""Check on your own GPU that the HB kernels give the bits published in the paper.

    bash setup.sh
    python verify.py                  # Qwen3-1.7B (T4, L4, A100)
    python verify.py --model 4B

Part 1 reads WikiText-2 tokens and compares the SHA-256 of all logits with Table 1.
Part 2 takes 8,192 tokens that were generated on an L4, computes their log-probabilities again here,
token by token with a KV cache, and compares them with the values recorded on the L4.
The exit code is 0 only if every check passes.
"""
import argparse, json, os, sys

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="1.7B", choices=("1.7B", "4B"))
ap.add_argument("--skip-generation", action="store_true", help="only part 1")
ap.add_argument("--batch", type=int, default=8, help="batch size of part 2; the bits must not depend on it")
args = ap.parse_args()

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HB_GRIDS", "hb")                 # do not build the comparison grids of Table 6
exec(open("experiments/fused.py").read())               # builds the kernels; defines W8, Fused, getD, wiki, sha, ...

TG, GPU = args.model, torch.cuda.get_device_name(0)
expected = json.load(open("expected.json"))[TG]
model = W8("Qwen/Qwen3-" + TG, ())
constants = getD(model, TG)                             # balancing constants, the same file on every GPU
model.direct("wb", constants)                           # integer weights, made from the unchanged weight file
net = Fused(model, constants)
tokens = wiki(model.tok)
results = []

def check(name, got, want):
    results.append(got == want)
    print(f"{'PASS' if got == want else 'FAIL'}  {name}\n      here  {got}\n      paper {want}", flush=True)

# Part 1: logits of whole prompts
for shape, want in expected["logits"].items():
    B, L = map(int, shape.split("x"))
    x, y = net.full(tokens[:B * L].view(B, L).to(dev))
    logits = net.head(x, y)
    check(f"{GPU}, Qwen3-{TG}, {B} x {L} tokens, {logits.numel():,} logits", sha(logits), want)
    del x, y, logits
    torch.cuda.empty_cache()

# Part 2: log-probabilities of tokens generated on an L4
if not args.skip_generation:
    from datasets import load_dataset
    stored = np.load(f"results/L4_v8/cache_{TG}.npz")
    gsm = load_dataset("openai/gsm8k", "main", split="test").select(range(24))
    prompts = [model.tok(f"Question: {e['question'].strip()}\nAnswer:").input_ids for e in gsm]
    wk, rng = tokens.tolist(), np.random.default_rng(1)
    prompts += [wk[i * 4000:i * 4000 + int(rng.integers(600, 1400))] for i in range(8)]
    length, N, NT = [len(p) for p in prompts], len(prompts), 256
    up = lambda n: -(-n // 128) * 128
    follow = torch.from_numpy(stored["hb_tok"]).to(dev)
    here = torch.zeros(N, NT, 2, device=dev)

    def logprobs(logits, tok):                          # at temperature 1 and 0.7
        f = logits.float()
        return torch.stack([F.log_softmax(f / t, -1).gather(1, tok[:, None])[:, 0] for t in (1.0, .7)], 1)

    for a in range(0, N, args.batch):
        b = min(args.batch, N - a)
        size = up(max(length[a:a + b]) + NT)
        cache, first = net.cache(b, size), []
        for c in range(0, b, 2):                        # read the prompts into the cache, two at a time
            e = min(2, b - c)
            L = up(max(length[a + c:a + c + e]))
            ids = torch.zeros(e, L, dtype=torch.long, device=dev)
            for j in range(e): ids[j, :length[a + c + j]] = torch.tensor(prompts[a + c + j], device=dev)
            x, y = net.full(ids, (c, cache))
            rows = torch.tensor([j * L + length[a + c + j] - 1 for j in range(e)], device=dev)
            first.append(net.head(x[rows], y[rows]))
        logits, pos = torch.cat(first), torch.tensor(length[a:a + b], dtype=torch.int32, device=dev)
        for t in range(NT):
            here[a:a + b, t] = logprobs(logits, follow[a:a + b, t])
            if t < NT - 1:
                logits = net.step(follow[a:a + b, t], pos, cache, size)
                pos = pos + 1
        del cache
        torch.cuda.empty_cache()
    differ = int((torch.from_numpy(stored["hb_lp"]).to(dev) != here).sum())
    print(f"      log-probabilities that differ from the L4: {differ} of {here.numel():,}")
    check(f"{GPU}, Qwen3-{TG}, generation log-probabilities, batch {args.batch}", sha(here.cpu()), expected["generation"])

print(f"{sum(results)} of {len(results)} checks passed")
sys.exit(0 if all(results) else 1)

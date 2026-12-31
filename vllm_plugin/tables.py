# logs of measure.py -> one markdown file and one JSON file.  python3 tables.py OUT_FOLDER LOG_FOLDER...
import sys,json,glob,os,re
d=sys.argv[1]; R=[]; os.makedirs(d,exist_ok=True)
for f in sorted((f for p in sys.argv[2:] for f in glob.glob(p+"/*.log")),key=os.path.basename):
    g=None
    for l in open(f,errors="replace"):
        i=l.find("OP {")
        if i<0: continue
        try: r=json.loads(l[i+3:])
        except ValueError: continue
        if "gpu" in r: g=next((k for k in("A100","H100","L4","RTX PRO 6000") if k in r["gpu"]),r["gpu"])
        r["GPU"]=g; r["file"]=os.path.basename(f); R.append(r)
NM={"vllm":"default vLLM","vllm_bi":"batch-invariant vLLM","vllm_bi_common":"batch-invariant vLLM, L4 tile table","hb":"HB","vllm032":"default vLLM 0.32.0","bitexact":"BitExact (exact)"}
def key(r):
    k="speed" if "speed" in r else "e2e" if "e2e" in r else "long" if "long" in r else "serve" if "serve" in r else None
    if not k: return None
    return (r["GPU"],r["clock"],r["model"],{"speed":r.get("speed"),"e2e":"whole request","long":"long prompt","serve":"128 mixed requests"}[k],tuple(r["size"]) if "size" in r else r.get("batch",0))
V={}
for r in R:
    k=key(r)
    if r["file"].startswith("r_c_prefix"): continue      # vLLM's prefix cache on: another setting
    if k: V.setdefault(k,{})[r["system"]]=(r["ms"] if "ms" in r else r["seconds"]*1e3,r.get("tokens_sha"),r.get("next_token_ms"))
J=[]
for k in V:
    base=next((b for b in("vllm","vllm032") if b in V[k]),None)
    for s,(ms,sha,nt) in V[k].items(): J.append(dict(gpu=k[0],clock=k[1],model=k[2],task=k[3],size=k[4],system=s,ms=ms,ratio=round(ms/V[k][base][0],4) if base else None,sha=sha,next_ms=nt))
B=[dict(gpu=r["GPU"],model=r["model"],system=r["system"],what=r["compare"],differ=r.get("log_probs_that_differ",r.get("sequences_that_split")),of=r.get("tokens",r.get("of")),mean=r.get("mean_gap")) for r in R if "compare" in r]
H=[dict(gpu=r["GPU"],model=r["model"],system=r["system"],tok=r["tokens_sha"],lp=r["log_prob_sha"]) for r in R if "log_prob_sha" in r]
json.dump(dict(time=J,bits=B,hash=H),open(d+"/tables.json","w"),ensure_ascii=False,indent=0)
o=["| GPU | clock | model | task | size | system | ms | default vLLM = 1 |","|---|---|---|---|---|---|---|---|"]+[f"| {j['gpu']} | {j['clock']} | {j['model']} | {j['task']} | {j['size']} | {NM[j['system']]} | {j['ms']:.2f} | {j['ratio'] or 0:.3f} |" for j in J]
o+=["","| GPU | model | system | comparison | differ | of |","|---|---|---|---|---|---|"]+[f"| {b['gpu']} | {b['model']} | {NM[b['system']]} | {b['what']} | {b['differ']} | {b['of']} |" for b in B]
open(d+"/tables.md","w").write("\n".join(o)+"\n"); print("\n".join(o))

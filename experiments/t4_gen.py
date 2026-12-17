exec(open("experiments/common8.py").read())
from datasets import load_dataset
NAME=os.environ["MODEL"]; TG=NAME.split("-")[-1]; NP,NT=32,128; R={}; old=np.load(f"out/gen_{TG}_L4_v7.npz"); R.update({k:old[k] for k in old.files})      # earlier L4 run: stock_b16, stock_b4, hb_b16, hb_b4
m=W8("Qwen/"+NAME,()); DS=getD(m,TG); m.direct("wb",DS); pr=[m.tok(f"Question: {e['question'].strip()}\nAnswer:").input_ids for e in load_dataset("openai/gsm8k","main",split="test").select(range(NP))]
def gen(bs):                     # greedy, every step recomputes the whole prefix; right padding to a multiple of 128
    out=[]
    for a in range(0,len(pr),bs):
        s=[list(p) for p in pr[a:a+bs]]; n0=[len(p) for p in s]; mx=-(-(max(n0)+NT)//128)*128; t=torch.zeros(len(s),mx,dtype=torch.long,device=dev)
        for j,p in enumerate(s): t[j,:len(p)]=torch.tensor(p,device=dev)
        pos=torch.tensor(n0,device=dev); r=torch.arange(len(s),device=dev)
        for _ in range(NT): l=-(-int(pos.max())//128)*128; h=m.bodyw(t[:,:l],"wb"); y=m.outw(h[r*l+pos-1]).argmax(-1); t[r,pos]=y; pos+=1
        out+=[t[j,n0[j]:n0[j]+NT].cpu().numpy() for j in range(len(s))]
    return np.stack(out)
def cmpg(a,b): n=min(len(R[a]),len(R[b])); d=R[a][:n]!=R[b][:n]; f=[int(x.argmax()) for x in d if x.any()]; log(compare=[a,b],model=NAME,texts_that_split=len(f),of=n,first_split_positions=sorted(f))
for bs in(16,4): t0=time.time(); R[f"v8_b{bs}"]=gen(bs); log(generated=f"v8_b{bs}",model=NAME,sha=hashlib.sha256(R[f"v8_b{bs}"].tobytes()).hexdigest()[:16],seconds=round(time.time()-t0,1))
np.savez(f"out/gen8_{TG}.npz",**R); cmpg("v8_b16","v8_b4"); cmpg("stock_b16","stock_b4"); cmpg("stock_b16","v8_b16"); cmpg("hb_b16","v8_b16")
tx={k:[m.tok.decode(x.tolist()) for x in R[k]] for k in("stock_b16","v8_b16")}; json.dump(dict(prompts=[m.tok.decode(p) for p in pr],**tx),open(f"out/gen8_{TG}.json","w"),ensure_ascii=False)
log(broken={k:dict(replacement_characters=sum("�" in t for t in v),empty=sum(not t.strip() for t in v),few_distinct_tokens=sum(len(set(x.tolist()))<20 for x in R[k])) for k,v in tx.items()}); log(done=True)

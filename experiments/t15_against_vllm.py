# (PART=prompts) writes the prompts for vLLM; (score) scores vLLM's texts with the stock PyTorch full pass, as a trainer does; (speed) the same speed cases for our kernels and for PyTorch SDPA.
import os
P_=os.environ["PART"]; os.environ["PART"]="model"; s=open("experiments/t10_cache.py").read(); s=s[:s.index("hs=lambda x:")]
a="            else: C[i][0][r,pk]"; assert s.count(a)==1
s=s.replace(a,"            elif NOCOPY: C[i][0][r,pk]=k.reshape(-1,D); C[i][1][r,pk]=v.reshape(-1,D); y=F.scaled_dot_product_attention(q.reshape(B*KV,1,H//KV,D),C[i][0][:,None,:lu],C[i][1][:,None,:lu],attn_mask=mask.expand(B,KV,1,lu).reshape(B*KV,1,1,lu)).reshape(B,H,D)\n"+a); NOCOPY=True
if P_=="prompts": s=s.replace('m=W8("Qwen/"+NAME,("stock",)); DS=getD(m,TG); H,KV=m.H,m.KV; nV=len(m.emb)','from transformers import AutoTokenizer; from types import SimpleNamespace; m=SimpleNamespace(tok=AutoTokenizer.from_pretrained("Qwen/"+NAME))')
exec(s)
if P_=="prompts": json.dump(dict(prompts=pr,wiki=wk[:40000]),open(f"out/prompts_{TG}.json","w")); raise SystemExit
med=lambda v: float(np.median(v))
for k in os.environ.get("SYSL","stock,hb").split(","):
    R=None
    if k=="hb": m.S.pop("stock"); m.head.pop("stock"); gc.collect(); torch.cuda.empty_cache(); m.direct("wb",DS)
    R=Run(k)
    if P_=="score":
        for f in("vllm","vllm_bi"):
            z=np.load(f"out/{f}_{TG}.npz"); tk=torch.from_numpy(z["tok"]).to(dev); b,_=rescore(R,tk,sorted(range(N),key=lambda j:(j*7)%N),4); b=b[...,0].double().cpu().numpy(); a=z["lp"]; d=np.abs(a-b)
            log(compare="vLLM generation against a PyTorch full pass",generator=f,scorer=k,model=NAME,tokens=a.size,log_probs_that_differ=int((a!=b).sum()),mean_gap=float(d.mean()),max_gap=float(d.max()),ratio_off_by_10_percent=int((np.abs(np.exp(b-a)-1)>.1).sum()))
    else:
        W_=torch.tensor(wk[:40000],device=dev)
        def first(B,L,C=None):
            t=W_[:B*L].view(B,L); h=torch.cat([R.full(t[c:c+PC],(c,C) if C else None).view(-1,L,m.d)[:,-1] for c in range(0,B,PC)]); return R.head(h.contiguous()).argmax(-1)
        PC=8
        for ck_,c in[z for z in(("default","-rgc"),("lock900","-lgc 900,900")) if z[0] in os.environ.get("CLOCKS","default,lock900").split(",")]:
            sh("nvidia-smi "+c); time.sleep(1); first(4,1024).cpu()
            for B,L in((1,1024),(1,2048),(4,1024),(1,4096)):
                v=[]
                for _ in range(11): torch.cuda.synchronize(); t0=time.perf_counter(); first(B,L).cpu(); v.append((time.perf_counter()-t0)*1e3)
                v=v[1:]; log(speed="read a prompt and give one token",system=k,model=NAME,clock=ck_,size=[B,L],ms=round(med(v),2),lo=round(min(v),2),hi=round(max(v),2),mhz=clk())
            for B in(1,8,32):
                Lm=up(512+129); C=[[torch.zeros(B*KV,Lm,D,dtype=BF,device=dev) for _ in "kv"]+([torch.zeros(B*KV,Lm,4,device=dev)] if R.hb else []) for _ in range(m.NL)]; v=[]
                for _ in range(3):
                    tok=first(B,512,C); pos=torch.full((B,),512,dtype=torch.int32,device=dev); torch.cuda.synchronize(); t0=time.perf_counter()
                    for _ in range(128): tok=R.head(R.step(tok,pos,C,Lm)).argmax(-1); tok.cpu(); pos=pos+1
                    v.append((time.perf_counter()-t0)*1e3/128)
                log(speed="one more token per sequence",system=k,model=NAME,clock=ck_,batch=B,prompt=512,ms=round(med(v),3),lo=round(min(v),3),hi=round(max(v),3)); del C; torch.cuda.empty_cache()
        sh("nvidia-smi -rgc")
log(done=True)

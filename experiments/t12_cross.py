# The texts and log-probabilities written on the L4 with a KV cache, scored again here by a full pass; and the same sampling run repeated here with a cache.
import os
os.environ["PART"]="model"; s=open("experiments/t10_cache.py").read(); s=s[:s.index("hs=lambda x:")]; T4_=os.environ.get("SMALL","0")=="1"
for a,b in(("for c in range(0,b,4):","for c in range(0,b,PC):"),("e=min(4,b-c)","e=min(PC,b-c)")): assert s.count(a)==1; s=s.replace(a,b)
PC=2 if T4_ else 4; exec(s); hs=lambda x:hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()[:16]; old=np.load(f"out/cache_{TG}_L4.npz"); GP=torch.cuda.get_device_name(0); order=sorted(range(N),key=lambda j:(j*5)%N); OUT={}
for k in os.environ.get("SYSL","stock,hb").split(","):
    R=None      # drops the last reference to the stock weights
    if k=="hb": m.S.pop("stock"); m.head.pop("stock"); gc.collect(); torch.cuda.empty_cache(); m.direct("wb",DS)
    R=Run(k); tk=torch.from_numpy(old[k+"_tok"]).to(dev); a=torch.from_numpy(old[k+"_lp"]).to(dev); t0=time.time(); b,_=rescore(R,tk,order,2 if T4_ else 4); d=(a.double()-b.double()).abs(); r=(b[...,0].double()-a[...,0].double()).exp()
    log(test="written on the L4 with a cache, scored here by a full pass",gpu=GP,system=k,model=NAME,tokens=tk.numel(),tokens_sha=hs(tk),log_probs_that_differ=dict(T1=int((a[...,0]!=b[...,0]).sum()),T07=int((a[...,1]!=b[...,1]).sum())),mean_gap_T1=float(d[...,0].mean()),max_gap_T1=float(d[...,0].max()),ratio_off_by_10_percent=int(((r-1).abs()>.1).sum()),log_prob_sha_L4=hs(a),log_prob_sha_here=hs(b),seconds=round(time.time()-t0,1)); OUT[k+"_lp_here"]=b.cpu().numpy()
    if os.environ.get("AGAIN","0")=="1":
        t0=time.time(); t2,p2,_,ms=generate(R,8 if T4_ else 32); log(test="the same sampling run with a cache, repeated here",gpu=GP,system=k,model=NAME,tokens_that_differ=int((t2!=tk).sum()),sequences_that_split=int((t2!=tk).any(1).sum()),of=N,log_probs_that_differ_T1=int((p2[...,0]!=a[...,0]).sum()),log_prob_sha_here=hs(p2),seconds=round(time.time()-t0,1)); OUT.update({k+"_tok_here":t2.cpu().numpy(),k+"_gen_lp_here":p2.cpu().numpy()})
np.savez(f"out/cross_{TG}_{k}.npz",**OUT); log(done=True)

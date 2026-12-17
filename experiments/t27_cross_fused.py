# the fused path on this GPU: (1) t21, against the unfused path here; (2) its cached steps against the log-probabilities the unfused path wrote on the L4 (tokens forced)
import os
q_=open("experiments/t21_fused_bits.py").read()
if os.environ.get("QUICK")=="1": q_=q_[:q_.index("W_=torch.tensor")]+"ref=st=None; Z=Fused(m,DS)\n"      # only part (2)
exec(q_); del ref,st; Z.nw=int(os.environ["NW"]) if "NW" in os.environ else None; gc.collect(); torch.cuda.empty_cache(); old=np.load(f"out/cache_{TG}_L4.npz"); BS=int(os.environ.get("BS","8")); tk=torch.from_numpy(old["hb_tok"]).to(dev); lp=torch.zeros(N,NT,2,device=dev); t0=time.time()
for a in range(0,N,BS):
    b=min(BS,N-a); Lm=up(max(n0[a:a+b])+NT); C=Z.cache(b,Lm); h=[]
    for c in range(0,b,2):
        e=min(2,b-c); L=up(max(n0[a+c:a+c+e])); t=torch.zeros(e,L,dtype=torch.long,device=dev)
        for j in range(e): t[j,:n0[a+c+j]]=torch.tensor(pr[a+c+j],device=dev)
        x,y=Z.full(t,(c,C)); r=torch.tensor([j*L+n0[a+c+j]-1 for j in range(e)],device=dev); h.append(Z.head(x[r],y[r]))
    lg=torch.cat(h); pos=torch.tensor(n0[a:a+b],dtype=torch.int32,device=dev)
    for t in range(NT):
        lp[a:a+b,t]=lps(lg,tk[a:a+b,t])
        if t<NT-1: lg=Z.step(tk[a:a+b,t],pos,C,Lm); pos=pos+1
    del C; torch.cuda.empty_cache()
o=torch.from_numpy(old["hb_lp"]).to(dev); d=(o.double()-lp.double()).abs(); log(compare="fused path here against the unfused path on the L4: cached steps",gpu=torch.cuda.get_device_name(0),model=TG,batch=BS,shared_head_warps=Z.nw,tokens=N*NT,log_probs_that_differ=dict(T1=int((o[...,0]!=lp[...,0]).sum()),T07=int((o[...,1]!=lp[...,1]).sum())),max_gap=float(d.max()),sha=sha(lp.cpu()),sha_L4=sha(o.cpu()),seconds=round(time.time()-t0,1),gib=round(torch.cuda.max_memory_allocated()/2**30,1))

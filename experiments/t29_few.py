# the few-row linear kernel: bits against tile 0 on every layer of the real model, and time per kind of layer by tile (weights read in model order, so they come from memory)
exec(open("experiments/fused.py").read()); med=lambda v: float(np.median(v)); TL=[int(x) for x in os.environ.get("TL","5,7,8,9,10,11,12,13,14,15").split(",")]
for NAME in os.environ.get("MODELS","Qwen3-1.7B,Qwen3-4B").split(","):
    TG=NAME.split("-")[-1]; m=W8("Qwen/"+NAME,()); DS=getD(m,TG); m.direct("wb",DS); merge(m); KD=("qkv","o","gu","d"); WS=[(k,w[k]) for w in m.S["wb"] for k in KD]+[("h",m.head["wb"])]; gc.collect(); torch.cuda.empty_cache()
    for n in(1,8,20,32):
        X={w[0].shape[1]:prepw(rn(n,w[0].shape[1])) for _,w in WS}; bad={t:0 for t in TL}; cnt=0
        for j,(k,w) in enumerate(WS):
            if j%16<4 or k=="h":
                r=wlin(X[w[0].shape[1]],w,0); cnt+=r.numel()
                for t in TL: bad[t]+=ne(wlin(X[w[0].shape[1]],w,t),r)
        T={}
        for k in KD+("h",):
            for t in TL:
                v=[]
                for _ in range(9):
                    [wlin(X[w[0].shape[1]],w,0) for k_,w in WS[:1]]; torch.cuda.synchronize(); t0=time.perf_counter(); [wlin(X[w[0].shape[1]],w,t) for k_,w in WS if k_==k]; torch.cuda.synchronize(); v.append((time.perf_counter()-t0)*1e3)
                T.setdefault(k,{})[t]=round(med(v),3)
        log(model=TG,rows=n,values=cnt,bits_that_differ=bad,ms=T,gb={k:round(sum(w[0].numel()*2 for k_,w in WS if k_==k)/1e9,2) for k in T},best_sum=round(sum(min(T[k].values()) for k in T),2),tile9_sum=round(sum(T[k][9] for k in T),2))
    del m,WS; gc.collect(); torch.cuda.empty_cache()
log(done=True)

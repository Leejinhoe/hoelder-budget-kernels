# one decoding step of the fused path as a CUDA graph: time by attention kernel (warps of the shared-head kernel; 0 = one head per block)
exec(open("experiments/fused.py").read()); med=lambda v: float(np.median(v))
for NAME in os.environ.get("MODELS","Qwen3-1.7B,Qwen3-4B").split(","):
    TG=NAME.split("-")[-1]; m=W8("Qwen/"+NAME,()); DS=getD(m,TG); m.direct("wb",DS); Z=Fused(m,DS); gc.collect(); torch.cuda.empty_cache(); W_=torch.tensor(json.load(open(f"out/prompts_{TG}.json"))["wiki"],device=dev); Lm=768
    for B in(1,8,32):
        T={}
        for ti in(9,None):
            for nw in((None,) if ti==9 else (0,4,8)):
                Z.tile=ti; Z.nw=nw; C=Z.cache(B,Lm); G,tok,pos,lg=Z.graph(B,C,Lm); v=[]
                for _ in range(3):
                    f=torch.cat([Z.first(W_[a*512:min(B,a+8)*512].view(-1,512),(a,C)) for a in range(0,B,8)]).argmax(-1); tok.copy_(f); pos.fill_(512); torch.cuda.synchronize(); t0=time.perf_counter()
                    for _ in range(128): G.replay(); tok.cpu()
                    v.append((time.perf_counter()-t0)*1e3/128)
                T[f"tile {ti}, warps {nw}"]=round(med(v),3); del C,G; torch.cuda.empty_cache()
        log(step_ms=T,model=TG,batch=B)
    del m,Z; gc.collect(); torch.cuda.empty_cache()
log(done=True)

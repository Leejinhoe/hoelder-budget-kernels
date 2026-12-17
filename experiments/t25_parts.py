# GPU time per kernel of one fused decoding step; env MODELS, CLOCK
exec(open("experiments/fused.py").read())
from torch.profiler import profile,ProfilerActivity
for NAME in os.environ.get("MODELS","Qwen3-1.7B,Qwen3-4B").split(","):
    TG=NAME.split("-")[-1]; m=W8("Qwen/"+NAME,()); DS=getD(m,TG); m.direct("wb",DS); Z=Fused(m,DS); gc.collect(); torch.cuda.empty_cache(); W_=torch.tensor(json.load(open(f"out/prompts_{TG}.json"))["wiki"],device=dev); Z.tile=9
    if os.environ.get("CLOCK")=="lock900": sh("nvidia-smi -lgc 900,900")
    for B in(1,32):
        Lm=768; C=Z.cache(B,Lm); tok=torch.cat([Z.first(W_[a*512:min(B,a+8)*512].view(-1,512),(a,C)) for a in range(0,B,8)]).argmax(-1); pos=torch.full((B,),512,dtype=torch.int32,device=dev); Z.step(tok,pos,C,Lm); torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA,ProfilerActivity.CPU]) as pf:
            for _ in range(4): Z.step(tok,pos,C,Lm).argmax(-1); torch.cuda.synchronize()
        pf.export_chrome_trace("/tmp/tr.json"); G={}
        for x in json.load(open("/tmp/tr.json"))["traceEvents"]:
            if x.get("cat")=="kernel": g=G.setdefault(x["name"][:46],[0,0.]); g[0]+=1; g[1]+=x["dur"]/4e3
        log(fused_step=TG,batch=B,gpu_ms=round(sum(b for _,b in G.values()),2),parts={k:[a//4,round(b,3)] for k,(a,b) in sorted(G.items(),key=lambda z:-z[1][1])[:12]}); del C
    Y=[]; WS=[(i,k,w[k]) for i,w in enumerate(m.S["wb"]) for k in("qkv","o","gu","d")]; X={w[0].shape[1]:prepw(rn(32,w[0].shape[1])) for _,_,w in WS}; T={}
    for k in("qkv","o","gu","d"):
        for ti in(0,1,4,5,7,8,9):
            v=[]
            for _ in range(7):
                torch.cuda.synchronize(); t=time.perf_counter(); [wlin(X[w[0].shape[1]],w,ti) for _,k_,w in WS if k_==k]; torch.cuda.synchronize(); v.append((time.perf_counter()-t)*1e3)
            T.setdefault(k,{})[ti]=round(float(np.median(v)),2)
    log(linear_by_tile=TG,rows=32,ms=T,gb={k:round(sum(w[0].numel()*2 for _,k_,w in WS if k_==k)/1e9,2) for k in T}); del X
    for B in(1,32):              # attention alone, with and without the branch on empty slots is the same kernel: time per call
        KV,H=m.KV,m.H; Lm=768; C=Z.cache(B,Lm)[0]; q=rn(B*H,D); o=torch.empty_like(q); p=torch.full((B,),512,dtype=torch.int32,device=dev); r={}
        for nm_,L_ in(("new",FU),("old",ctypes.CDLL("./pdec.so"))):
            [ck(L_.hb_decode(P(q),*[P(t) for t in C],P(o),P(p),B,H,KV,Lm)) for _ in range(5)]; torch.cuda.synchronize(); t=time.perf_counter(); [ck(L_.hb_decode(P(q),*[P(t) for t in C],P(o),P(p),B,H,KV,Lm)) for _ in range(200)]; torch.cuda.synchronize(); r[nm_]=round((time.perf_counter()-t)*5,4)
        log(attention_call=TG,batch=B,ms=r)
    sh("nvidia-smi -rgc"); del m,Z,WS; gc.collect(); torch.cuda.empty_cache()
log(done=True)

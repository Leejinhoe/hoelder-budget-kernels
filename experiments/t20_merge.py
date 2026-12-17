# (1) q,k,v and gate,up stacked into one weight matrix each (same input, so the same bits) against separate calls; (2) GPU time of a prompt pass by kind of work
exec(open("experiments/common8.py").read())
from torch.profiler import profile,ProfilerActivity
med=lambda v: float(np.median(v))
def clock(c): sh("nvidia-smi "+("-lgc 900,900" if c=="lock900" else "-rgc")); time.sleep(.5)
def fam(n):
    for a,b in(("prepx","integer grid"),("hbl::linear","linear"),("hb::","attention"),("rms","norm"),("layer_norm","norm")):
        if a in n: return b
    return "rest: "+n[:60]
for NAME in("Qwen3-1.7B","Qwen3-4B"):
    TG=NAME.split("-")[-1]; m=W8("Qwen/"+NAME,()); DS=getD(m,TG); m.direct("wb",DS); S=m.S["wb"]; wk=wiki(m.tok,"test")[:2048].to(dev)
    for c in("lock900","default"):
        clock(c)
        def one():
            h=m.bodyw(wk.view(1,2048),"wb")[-1:].contiguous(); return m.outw(h)
        one(); v=[]
        for _ in range(5): torch.cuda.synchronize(); t=time.perf_counter(); one(); torch.cuda.synchronize(); v.append((time.perf_counter()-t)*1e3)
        with profile(activities=[ProfilerActivity.CUDA,ProfilerActivity.CPU]) as pf: one(); torch.cuda.synchronize()
        pf.export_chrome_trace("/tmp/tr.json"); G={}
        for x in json.load(open("/tmp/tr.json"))["traceEvents"]:
            if x.get("cat")=="kernel": g=G.setdefault(fam(x["name"]),[0,0.]); g[0]+=1; g[1]+=x["dur"]/1e3
        log(prompt_pass=[1,2048],model=TG,clock=c,ms=round(med(v),2),gpu_ms={k:[a,round(b,2)] for k,(a,b) in sorted(G.items(),key=lambda z:-z[1][1])[:14]},gpu_sum=round(sum(b for _,b in G.values()),2))
    cat=lambda l,ks:(torch.cat([l[k][0] for k in ks]),torch.cat([l[k][1] for k in ks])); ONE=[S[i][a] for i in range(m.NL) for a in "qkvogud"]+[m.head["wb"]]; MG=[w for i in range(m.NL) for w in(cat(S[i],"qkv"),S[i]["o"],cat(S[i],"gu"),S[i]["d"])]+[m.head["wb"]]
    for n in(1,32,2048):
        X={d:prepw(rn(n,d)) for d in{w[0].shape[1] for w in ONE}}; a=torch.cat([wlin(X[w[0].shape[1]],w) for w in ONE[:3]],1); b=wlin(X[ONE[0][0].shape[1]],MG[0]); e=torch.cat([wlin(X[w[0].shape[1]],w) for w in ONE[4:6]],1); f=wlin(X[ONE[4][0].shape[1]],MG[2]); df=ne(a,b)+ne(e,f); del a,b,e,f
        for c in("lock900","default"):
            clock(c); r={}
            for nm_,WS in(("separate",ONE),("merged",MG)):
                for ti in((None,) if n==2048 else(0,9)):
                    q=WS[:-1] if n==2048 else WS; v=[]
                    for _ in range(3 if n==2048 else 9):
                        torch.cuda.synchronize(); t=time.perf_counter()
                        for w in q: wlin(X[w[0].shape[1]],w,ti)
                        torch.cuda.synchronize(); v.append((time.perf_counter()-t)*1e3)
                    r[f"{nm_}, tile {ti}"]=round(med(v),2)
            log(linear=TG,clock=c,rows=n,ms=r,values_that_differ=df)
        del X
    sh("nvidia-smi -rgc"); del m,S,ONE,MG; gc.collect(); torch.cuda.empty_cache()
log(done=True)

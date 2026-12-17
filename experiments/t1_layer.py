exec(open("experiments/common8.py").read())
# exactness against FP64 (the integer sums are below 2^31, so FP64 is exact), then speed per tile
def wbk(d): b=d//128; k=(b+9)//10; return (b+k-1)//k*128
def ref(z,w): hf=lambda q:q.view(torch.half).double(); T=hf(z[0])@hf(w[0]).T; return (T.float()*(z[1][:,None]*w[1][None])).to(BF),T
def worst(q,d): return max(float(q.view(torch.half)[:,a:a+wbk(d)].double().pow(2).sum(1).max()) for a in range(0,d,wbk(d)))
bad=0; chk=0; peak=0
for d in(128,1024,1280,1408,2048,2560,4096,6144,9728,10240,12288,20480,40960):
    U=20 if (d//128+9)//10<=8 else 21 if (d//128+9)//10<=16 else 22
    for kind in("normal","heavy","spike","same","const"):
        n=m_=256; x=torch.randn(n,d,device=dev); w=torch.randn(m_,d,device=dev)
        if kind=="heavy": x=x*torch.exp(2*torch.randn(n,d,device=dev)); w=w*torch.exp(2*torch.randn(m_,d,device=dev))
        if kind=="spike": x[:,::511]*=300; w[:,::511]*=300
        if kind=="same": w=x.clone()
        if kind=="const": x=torch.ones(n,d,device=dev)*torch.rand(n,1,device=dev); w=torch.ones(m_,d,device=dev)*torch.rand(m_,1,device=dev)
        x,w=x.to(BF),w.to(BF); Db=torch.exp(torch.randn(d,device=dev)).clamp(1/64,64).to(BF)
        for a,b in((prepw(x),prepw(w)),(prepw(x,Db),prepw(w,Db,2))):
            lim=2**24-2**(U-1); p=max(worst(a[0],d),worst(b[0],d))/lim; peak=max(peak,p); y,T=ref(a,b); assert float(T.abs().max())<2**31+2**24
            for t in(0,1,2,"plain") if not T4 else ("plain",): bad+=ne(wlin(a,b,t),y); chk+=y.numel()
log(test="against exact FP64",values=chk,bits_that_differ=bad,largest_share_of_the_norm_budget=round(peak,6))
if not T4:
    sh("nvidia-smi -rgc")
    for n,m_,d_ in((1024,4096,2560),(1024,1024,2560),(1024,2560,4096),(1024,9728,2560),(1024,2560,9728),(2048,4096,2560),(2048,1024,2560),(2048,2560,4096),(2048,9728,2560),(2048,2560,9728),(4096,4096,2560),(4096,1024,2560),(4096,2560,4096),(4096,9728,2560),(4096,2560,9728),(2048,151936,2560),(2048,2048,2048),(2048,1024,2048),(2048,6144,2048),(2048,2048,6144)):
        x,w=rn(n,d_),rn(m_,d_); Db=torch.ones(d_,dtype=BF,device=dev); a,b=prepw(x,Db),prepw(w,Db,2); a0,b0=prepx("hb",x),prepx("hb",w)
        r=bench({"cublas":lambda:F.linear(x,w),"v7":lambda:hlin(a0,b0),**{f"tile{t}":(lambda t=t:wlin(a,b,t)) for t in(0,1,2)},"grid7":lambda:prepx("hb",x),"grid8":lambda:prepw(x,Db)},rep=2,sec=.15); c=r["cublas"]["ms"]; log(shape=[n,m_,d_],cublas_ms=c,chosen=pick(n,m_,d_),ratio={k:round(v["ms"]/c,3) for k,v in r.items()}); del x,w,a,b,a0,b0
log(done=True)

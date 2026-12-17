exec(open("experiments/common8.py").read())
NAME=os.environ["MODEL"]; TG=NAME.split("-")[-1]; PART=os.environ.get("PART","speed,bits,kl").split(","); GP=torch.cuda.get_device_name(0).replace("NVIDIA ","").replace("Tesla ","").split("-")[0]; V8="wb"
SL=os.environ.get("SYSL","stock,nocopy,hb,wb").split(","); m=W8("Qwen/"+NAME,("stock","hb") if "hb" in SL else ("stock",)); ids=wiki(m.tok); DS=getD(m,TG,make=True); m.add("wb",DS); SYS["wb"]=("wb","hb")
if "speed" in PART:
    for tag,cmd in(("default","nvidia-smi -rgc"),("lock900","nvidia-smi -lgc 900,900"))[:1 if os.environ.get("DEFONLY","1")=="1" else 2]:
        sh(cmd); time.sleep(2)
        for B,L in((1,1024),(1,2048),(4,1024),(1,4096)):
            x=ids[:B*L].view(B,L).to(dev); r=bench({k:(lambda k=k:m(x,*SYS[k])) for k in SL},rep=5,sec=1.); s=r["stock"]["ms"]; log(model=NAME,clock=tag,size=[B,L],ms={k:v["ms"] for k,v in r.items()},lohi={k:[v["lo"],v["hi"]] for k,v in r.items()},mhz={k:v["mhz"] for k,v in r.items()},watt={k:v["watt"] for k,v in r.items()},ratio={k:round(v["ms"]/s,4) for k,v in r.items()},wb_over_nocopy=round(r["wb"]["ms"]/r["nocopy"]["ms"],4))
        EV=[]; ON=[False]; keep_=(F.linear,hlin,prepx,hatt,flash,wlin,prepw)
        def wrap(f,name):
            def g(*a,**k):
                if not ON[0]: return f(*a,**k)
                s,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True); s.record(); y=f(*a,**k); e.record(); EV.append((name(*a,**k),s,e)); return y
            return g
        F.linear=wrap(F.linear,lambda x,w,*a:"lm_head" if w.shape[0]>1e5 else "linear"); hlin=wrap(hlin,lambda z,w:"lm_head" if w[0].shape[0]>1e5 else "linear"); wlin=wrap(wlin,lambda z,w:"lm_head" if w[0].shape[0]>1e5 else "linear"); prepx=wrap(prepx,lambda *a:"grid"); prepw=wrap(prepw,lambda *a:"grid"); hatt=wrap(hatt,lambda *a:"attention"); flash=wrap(flash,lambda *a:"attention")
        x=ids[:2048].view(1,2048).to(dev); o={}
        for k in[z for z in SL if z!="nocopy"]:
            f=lambda:m(x,*SYS[k]); en(f,.5); a={}
            for _ in range(10):
                EV.clear(); ON[0]=True; f(); torch.cuda.synchronize(); ON[0]=False
                for n_,p,q in EV: a[n_]=a.get(n_,0)+p.elapsed_time(q)/10
            o[k]={n_:round(v,2) for n_,v in a.items()}
        log(parts=tag,model=NAME,ms=o); F.linear,hlin,prepx,hatt,flash,wlin,prepw=keep_
    sh("nvidia-smi -rgc")
if "bits" in PART:
    L=1024; V=m.emb.shape[0]; X=ids[:33*L].to(dev); seq=lambda i,l=L:X[i*L:i*L+l]
    for sy in("wb","stock"):
        keep={}; hs=[]
        for b in range(0,32,4):
            o=m(torch.stack([seq(i) for i in range(b,b+4)]),*SYS[sy]).view(4,L,V)
            for j in range(4):
                hs.append(sha(o[j]))
                if b+j<8: keep[b+j]=o[j].cpu()
        log(sys=sy,model=NAME,gpu=GP,all_sha=hashlib.sha256("".join(hs).encode()).hexdigest()[:16],first=hs[:3])
        def cmp(nm,groups):
            d=n=0
            for ix,l in groups:
                o=m(torch.stack([seq(i,l) for i in ix]),*SYS[sy]).view(len(ix),l,V)
                for j,i in enumerate(ix): z=o[j][:L]; k=keep[i][:len(z)].to(dev); d+=ne(k,z); n+=z.numel()
            log(sys=sy,change=nm,logits_that_differ=d,of=n,percent=round(100*d/n,3))
        cmp("repeat",[([0,1,2,3],L),([4,5,6,7],L)]); cmp("order in the batch",[([3,2,1,0],L),([6,5,4,7],L)]); cmp("batch 1",[([i],L) for i in range(8)]); cmp("batch 8",[(list(range(8)),L)]); cmp("length 512",[([0,1,2,3],512),([4,5,6,7],512)]); cmp("length 2048",[([i],2*L) for i in range(8)]); del keep,o
if "kl" in PART:
    L=2048; NW=int(os.environ.get("NW","64")); src=open("experiments/p3_accuracy.py").read(); BK32=[SDPBackend.EFFICIENT_ATTENTION,SDPBackend.MATH]; exec(src[src.index("class Ref:"):src.index("G=np.random")])
    X=ids[:NW*L].view(NW,L).to(dev); H32=torch.cat(Ref(m).hidden([X[i:i+4] for i in range(0,NW,4)])).view(NW,L,-1); hw=m.head["stock"].float(); m.add("wide",None); SYS["wide"]=("wide","hb"); T={}; G_=np.random.default_rng(0); ci=lambda d:[round(float(t),6) for t in np.quantile(d[G_.integers(0,len(d),(20000,len(d)))].mean(1),[.025,.975])]
    for nm_ in("stock","hb","wide","wb"):
        rows=[]
        for w in range(NW):
            h=H32[w].to(dev); lg=m(X[w:w+1],*SYS[nm_]); r=[0.,0,0.]; y=X[w,1:]
            for a in range(0,L-1,512): b=min(a+512,L-1); R=torch.log_softmax(F.linear(h[a:b],hw).double(),-1); Q=torch.log_softmax(lg[a:b].double(),-1); r[0]+=float((R.exp()*(R-Q)).sum()); r[1]+=int((R.argmax(-1)!=Q.argmax(-1)).sum()); r[2]-=float(Q.gather(1,y[a:b,None]).sum())
            rows.append([t/(L-1) for t in r])
        A=np.array(rows); T[nm_]=A; e=dict(system=nm_,model=NAME,tokens=NW*(L-1),kl=round(float(A[:,0].mean()),6),kl_median_window=round(float(np.median(A[:,0])),6),top1_changed=round(float(A[:,1].mean()),5),ppl=round(float(np.exp(A[:,2].mean())),4))
        for b in("stock","hb"):
            if b in T and b!=nm_: e[f"kl_minus_{b}"]=ci(A[:,0]-T[b][:,0])
        log(**e)
    np.savez(f"out/v8_kl_{TG}.npz",**T)
log(done=True)

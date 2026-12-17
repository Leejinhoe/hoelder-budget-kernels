# Where does one decoding step spend its time?  (1) step issued from Python, (2) the same step recorded as a CUDA graph, (3) GPU time per kernel.
import os,re
os.environ["PART"]="model"; s=open("experiments/t10_cache.py").read(); s=s[:s.index("hs=lambda x:")]
def rp1(a,b):
    global s; assert s.count(a)==1,(a,s.count(a)); s=s.replace(a,b)
rp1("lu=int(pos.max())+1","lu=Lm"); rp1("            else: C[i][0][r,pk]","            else: C[i][0][r,pk]=k.reshape(-1,D); C[i][1][r,pk]=v.reshape(-1,D); y=F.scaled_dot_product_attention(q.reshape(B*KV,1,H//KV,D),C[i][0][:,None],C[i][1][:,None],attn_mask=mask.expand(B,KV,1,lu).reshape(B*KV,1,1,lu)).reshape(B,H,D)\n            if 0: C[i][0][r,pk]")      # fixed shapes, K and V read in place
exec(s); W_=torch.tensor(wk[:40000],device=dev); med=lambda v: float(np.median(v)); CL=os.environ.get("CLOCKS","lock900,default").split(",")
def stream(p): [L_.hb_stream(ctypes.c_void_p(p)) for L_ in(MW,LW,DC)]
def family(n):
    for a,b in(("hbd::dec","attention"),("hbd::put","cache write"),("prepx","integer grid"),("hbl::linear","linear and output layer"),("gemm","linear and output layer"),("cublas","linear and output layer"),("gemv","linear and output layer"),("softmax","other"),("rms","other")):
        if a in n: return b
    return "other"
for k in os.environ.get("SYSL","stock,hb").split(","):
    R=None
    if k=="hb": m.S.pop("stock",0); m.head.pop("stock",0); gc.collect(); torch.cuda.empty_cache(); m.direct("wb",DS)
    R=Run(k)
    for ck_ in CL:
        sh("nvidia-smi "+("-lgc 900,900" if ck_=="lock900" else "-rgc")); time.sleep(1)
        for B in(1,8,32):
            Lm=up(512+129); C=[[torch.zeros(B*KV,Lm,D,dtype=BF,device=dev) for _ in "kv"]+([torch.zeros(B*KV,Lm,4,device=dev)] if R.hb else []) for _ in range(m.NL)]; t=W_[:B*512].view(B,512)
            def start(): h=torch.cat([R.full(t[c:c+8],(c,C)).view(-1,512,m.d)[:,-1] for c in range(0,B,8)]); return R.head(h.contiguous()).argmax(-1)
            P0=torch.full((B,),512,dtype=torch.int32,device=dev); one=lambda a,p:R.head(R.step(a,p,C,Lm)); res={}; T_={}
            for mode in("python","graph"):
                tok=start(); tin,pin=tok.clone(),P0.clone(); one(tin,pin)
                if mode=="graph":
                    g=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        if R.hb: stream(torch.cuda.current_stream().cuda_stream)
                        out=one(tin,pin); arg=out.argmax(-1)
                    if R.hb: stream(0)
                v=[]; iss=[]
                for rep in range(3):
                    tok=start(); tin.copy_(tok); pin.copy_(P0); hh=hashlib.sha256(); torch.cuda.synchronize(); a0=time.perf_counter(); q=0.; tt=[]
                    for j in range(128):
                        b0=time.perf_counter()
                        if mode=="graph": g.replay(); lg,ar=out,arg
                        else: lg=one(tin,pin); ar=lg.argmax(-1)
                        q+=time.perf_counter()-b0; tt.append(ar.cpu()); tin.copy_(ar); pin.add_(1)
                    v.append((time.perf_counter()-a0)*1e3/128); iss.append(q*1e3/128)
                res[mode]=round(med(v),3); T_[mode]=torch.stack(tt); res[mode+"_issue"]=round(med(iss),3); last=lg.clone(); T_[mode+"_l"]=last
            e=dict(step=k,model=NAME,clock=ck_,batch=B,ms_from_python=res["python"],ms_python_spends_issuing=res["python_issue"],ms_as_graph=res["graph"],tokens_equal=bool(torch.equal(T_["python"],T_["graph"])),last_logits_that_differ=ne(T_["python_l"],T_["graph_l"]))
            if ck_=="lock900":
                from torch.profiler import profile,ProfilerActivity
                tin.copy_(start()); pin.copy_(P0); one(tin,pin); torch.cuda.synchronize()
                with profile(activities=[ProfilerActivity.CUDA,ProfilerActivity.CPU]) as pf:
                    for _ in range(4): one(tin,pin).argmax(-1); torch.cuda.synchronize()
                pf.export_chrome_trace("/tmp/tr.json"); ev=[x for x in json.load(open("/tmp/tr.json"))["traceEvents"] if x.get("cat")=="kernel"]; G_={}
                for x in ev: f=family(x["name"]); c=G_.setdefault(f,[0,0.]); c[0]+=1; c[1]+=x["dur"]
                e["gpu_ms_per_step"]={f:round(c[1]/4e3,3) for f,c in G_.items()}; e["kernels_per_step"]={f:c[0]//4 for f,c in G_.items()}
                oth={}
                for x in ev: oth[x["name"][:70]]=oth.get(x["name"][:70],0)+x["dur"]/4e3
                if B==32: log(largest={a:round(b,3) for a,b in sorted(oth.items(),key=lambda z:-z[1])[:9]})
            log(**e); g.reset(); del g,out,arg,C; gc.collect(); torch.cuda.empty_cache()
    sh("nvidia-smi -rgc")
log(done=True)

exec(open("experiments/common.py").read())
for r in ThreadPoolExecutor(2).map(cc,["-o pmw.so kernels/hb_model_wide.cu"]+([] if T4 else ["-I cutlass/include -o plw.so kernels/hb_linear_wide.cu"])):
    if r[1]: log(error=r[2],cmd=r[0]); raise SystemExit
MW=ctypes.CDLL("./pmw.so"); LW=None if T4 else ctypes.CDLL("./plw.so"); TILE=None
def prepw(x,D_=None,kind=1): n,d=x.shape; q=torch.empty(n,d,dtype=BF,device=dev); s=torch.empty(n,device=dev); ck(MW.hb_prepw(0 if D_ is None else kind,P(x),P(D_),P(q),P(s),n,d)); return q,s
def pick(n,m,d): k=n*m; return TILE if TILE is not None else (2 if k>10e6 or (d>4096 and k>5e6) else 0 if k<2.2e6 else 1) if AR=="89" else 2 if k>9e6 else 1 if k>4.5e6 or (d>4096 and k>2e6) else 0      # speed only; never changes a bit
def wlin(z,w,tile=None):
    n,m,d=z[0].shape[0],w[0].shape[0],w[0].shape[1]; y=torch.empty(n,m,dtype=BF,device=dev); a=(P(z[0]),P(z[1]),P(w[0]),P(w[1]),P(y),n,m,d)
    ck(MW.hb_linear(*a) if T4 or tile=="plain" else LW.hb_lin(*a,pick(n,m,d) if tile is None else tile)); return y
SITE={"q":"a","k":"a","v":"a","o":"o","g":"m","u":"m","d":"d"}
def cal(m,ids):                  # balancing constants D = sqrt(rms of normalised w / rms of normalised x) per dimension and site, from the stock model; BF16, stored in a file and shipped with the weights
    XR={}; W0=m.S["stock"]
    def rec(k,x): r=x.float(); r=(r/r.norm(dim=1,keepdim=True).clamp_min(1e-30)).pow(2).mean(0); XR[k]=XR.get(k,0)+r; return x
    for c in ids: h=m.bodyw(c[None],"stock",rec); rec((-1,"h"),h)
    wr=lambda ws: sum((w.float()/w.float().norm(dim=1,keepdim=True).clamp_min(1e-30)).pow(2).mean(0) for w in ws); f=lambda k,ws:(wr(ws).clamp_min(1e-12)/XR[k].clamp_min(1e-12)).pow(.25).clamp(1/64,64).to(BF)
    DS={(i,s):f((i,s),[W0[i][a] for a in al]) for i in range(m.NL) for s,al in(("a","qkv"),("o","o"),("m","gu"),("d","d"))}; DS[-1,"h"]=f((-1,"h"),[m.head["stock"]]); return DS
class W8(LM):                    # systems: wide (groups of up to 1280), wb (wide and balanced)
    def add(s,k,DS=None):
        s.DS=getattr(s,"DS",{}); s.DS[k]=DS; g=lambda key,w:prepw(w,DS[key] if DS else None,2); s.S[k]=[{a:g((i,SITE[a]),s.S["stock"][i][a]) for _,a in enumerate("qkvogud")} for i in range(s.NL)]; s.head[k]=g((-1,"h"),s.head["stock"])
    def direct(s,k,DS):          # the same as add, straight from the weight file: never holds a second copy (small GPUs)
        from safetensors import safe_open
        where={}
        for f in sorted(os.listdir(s.dir)):
            if f.endswith(".safetensors"):
                h=safe_open(os.path.join(s.dir,f),"pt",device="cpu")
                for n in h.keys(): where[n]=h
        get=lambda n: where[n].get_tensor(n).to(BF).to(dev); s.DS=getattr(s,"DS",{}); s.DS[k]=DS; s.head[k]=prepw(get("lm_head.weight") if "lm_head.weight" in where else s.emb,DS[-1,"h"],2); s.S[k]=[{} for _ in range(s.NL)]
        for i in range(s.NL):
            for a,n in LNM: s.S[k][i][a]=prepw(get(f"model.layers.{i}.{n}_proj.weight"),DS[i,SITE[a]],2)
        torch.cuda.empty_cache()
    def outw(s,h,lin="wb"): n=len(h); r=-n%128; h=torch.cat([h,h[:1].expand(r,-1)]) if r else h; DS=s.DS[lin]; return wlin(prepw(h,DS[-1,"h"] if DS else None),s.head[lin])[:n]
    def bodyw(s,ids,lin,rec=None):
        B,L=ids.shape; n=B*L; H,KV=s.H,s.KV; co,si=s.cs(L); x=s.emb[ids.reshape(-1)]; DS=None if rec else s.DS[lin]; g=rec if rec else (lambda k,t:prepw(t,DS[k] if DS else None)); f=F.linear if rec else wlin
        nm=lambda t,w:F.rms_norm(t,(t.shape[-1],),w,1e-6); rp=lambda t:t*co+torch.cat((-t[...,64:],t[...,:64]),-1)*si; sp=lambda t:t.view(B,L,-1,D).transpose(1,2).contiguous()
        for i,(N,w) in enumerate(zip(s.N,s.S[lin])):
            z=g((i,"a"),nm(x,N["n1"])); q,k,v=sp(f(z,w["q"])),sp(f(z,w["k"])),sp(f(z,w["v"])); q,k=rp(nm(q,N["qn"])),rp(nm(k,N["kn"])); t=(q.reshape(-1,D),k.reshape(-1,D),v.reshape(-1,D),B,H,KV,L); del q,k,v
            y=flash(*t) if rec else hatt("hb",*t); del t; x=x+f(g((i,"o"),y.view(B,H,L,D).transpose(1,2).reshape(n,-1)),w["o"]); z=g((i,"m"),nm(x,N["n2"])); x=x+f(g((i,"d"),F.silu(f(z,w["g"]))*f(z,w["u"])),w["d"])
        return nm(x,s.nf)
    def __call__(s,ids,lin="hb",att="hb"):
        if lin not in("wide","wb"): return super().__call__(ids,lin,att)
        h=s.bodyw(ids,lin); n=len(h); r=-n%128; h=torch.cat([h,h[:1].expand(r,-1)]) if r else h; DS=s.DS[lin]; return wlin(prepw(h,DS[-1,"h"] if DS else None),s.head[lin])[:n]
def getD(m,TG,make=False):       # the file fixes the constants, so every GPU uses the same ones
    p=f"constants/D_{TG}.npz"
    if make and not os.path.exists(p): D0=cal(m,wiki(m.tok,"validation")[:4096].view(2,2048).to(dev)); np.savez(p,**{f"{i}_{s}":t.view(torch.int16).cpu().numpy() for (i,s),t in D0.items()})
    z=np.load(p); log(balancing_constants=hashlib.sha256(b"".join(z[k].tobytes() for k in sorted(z.files))).hexdigest()[:16]); return {(int(k.split("_")[0]),k.split("_")[1]):torch.from_numpy(z[k]).to(dev).view(BF) for k in z.files}

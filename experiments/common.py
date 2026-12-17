# HB paper experiments: shared code.  NAME, systems and sizes come from the script that execs this file.
import json,shutil,ctypes,subprocess,hashlib,os,time,threading,gc
import numpy as np, torch, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from torch.nn.attention import SDPBackend, sdpa_kernel
os.chdir(os.environ.get("HB_ROOT",os.getcwd())); os.makedirs("out",exist_ok=True); dev="cuda"; D=128; torch.set_grad_enabled(False); BF=torch.bfloat16; P=lambda x: ctypes.c_void_p(x.data_ptr()) if torch.is_tensor(x) else x
def log(**k): print("OP "+json.dumps(k),flush=True)
def sh(c): return subprocess.run(c,shell=True,capture_output=True,text=True).stdout
a_,b_=torch.cuda.get_device_capability(); T4=a_<8; AR=f"{a_}{b_}"; NVCC=shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"; NV=f"{NVCC} -O3 --fmad=false -std=c++17 -shared -Xcompiler -fPIC -arch=sm_{AR} -DSTG={1 if T4 else 2} "
GEO={"hb":"","max":"-DMAXB","int8":"-DINT8B"}; GEO={k:v for k,v in GEO.items() if k in os.environ.get("HB_GRIDS","hb,max,int8").split(",")}      # max, int8: the other grids of Table 6
def cc(c): r=subprocess.run(NV+c,shell=True,capture_output=True,text=True); return (c,r.returncode,r.stderr[-900:])
jobs=[f"{f} -o pm_{k}.so kernels/hb_model.cu" for k,f in GEO.items() if not os.path.exists(f"pm_{k}.so")]+([] if T4 or os.path.exists("pl.so") else ["-I cutlass/include -o pl.so kernels/hb_linear_cutlass.cu"])
for r in ThreadPoolExecutor(4).map(cc,jobs):
    if r[1]: log(error=r); raise SystemExit
torch.zeros(1,device=dev); ML={k:ctypes.CDLL(f"./pm_{k}.so") for k in GEO}; LN=None if T4 else ctypes.CDLL("./pl.so")
def ck(r): assert r==0,r
def prepx(g,x): n,d=x.shape; q=torch.empty(n,d,dtype=BF,device=dev); s=torch.empty(n,device=dev); ck(ML[g].hb_prepx(0,P(x),None,None,P(q),P(s),n,d,0)); return q,s
def hlin(z,w):
    n,m,d=z[0].shape[0],w[0].shape[0],w[0].shape[1]; y=torch.empty(n,m,dtype=BF,device=dev)
    ck(ML["hb"].hb_linear(P(z[0]),P(z[1]),P(w[0]),P(w[1]),P(y),n,m,d) if T4 else LN.hb_linear2(P(z[0]),P(z[1]),P(w[0]),P(w[1]),P(y),n,m,d)); return y
def hatt(g,q,k,va,B,H,KV,L): y=torch.empty_like(q); k1,v1=torch.empty_like(k),torch.empty_like(va); st=torch.empty(B*KV*(L+64),4,device=dev); ck(ML[g].hb_attention(P(q),P(k),P(va),P(y),P(k1),P(v1),P(st),B*H,B*KV,L)); return y
BK=[SDPBackend.EFFICIENT_ATTENTION,SDPBackend.MATH] if T4 else [SDPBackend.FLASH_ATTENTION]      # Turing has no FlashAttention backend
def flash(q,k,v,B,H,KV,L):       # plain SDPA call: K and V repeated for the shared heads
    K,V=[t.view(B,KV,L,D).repeat_interleave(H//KV,1) for t in(k,v)]
    with sdpa_kernel(BK): return F.scaled_dot_product_attention(q.view(B,H,L,D),K,V,is_causal=True).contiguous().view(B*H*L,D)
def flash_nocopy(q,k,v,B,H,KV,L):
    s=H//KV; n=B*KV; Q=q.view(n,s,L,D).transpose(0,1); K,V=[t.view(1,n,L,D).expand(s,n,L,D) for t in(k,v)]
    with sdpa_kernel(BK): return F.scaled_dot_product_attention(Q,K,V,is_causal=True).transpose(0,1).reshape(B*H*L,D)
sha=lambda x: hashlib.sha256((x.contiguous().view(torch.int16) if x.dtype==BF else x.contiguous()).cpu().numpy().tobytes()).hexdigest()[:16]
ne=lambda p,q:int((p.view(torch.int16)!=q.view(torch.int16)).sum())
rn=lambda *s: torch.randn(*s,device=dev).to(BF)
NVL=ctypes.CDLL("libnvidia-ml.so.1"); NVL.nvmlInit_v2(); hd=ctypes.c_void_p(); NVL.nvmlDeviceGetHandleByIndex_v2(0,ctypes.byref(hd))
def mJ(): v=ctypes.c_ulonglong(); r=NVL.nvmlDeviceGetTotalEnergyConsumption(hd,ctypes.byref(v)); return v.value if r==0 else 0
def clk(): v=ctypes.c_uint(); NVL.nvmlDeviceGetClockInfo(hd,1,ctypes.byref(v)); return v.value
def en(f,sec=1.5,warm=.5):       # sustained load; time, power, energy, clock
    torch.cuda.synchronize(); t=time.perf_counter(); f(); torch.cuda.synchronize(); n=max(1,int(.08/max(1e-5,time.perf_counter()-t))); t=time.perf_counter()
    while time.perf_counter()-t<warm:
        for _ in range(n): f()
        torch.cuda.synchronize()
    c=0; m=[]; e0=mJ(); t=time.perf_counter()
    while time.perf_counter()-t<sec:
        for _ in range(n): f()
        m.append(clk()); torch.cuda.synchronize(); c+=n
    T=time.perf_counter()-t; E=mJ()-e0; return [T/c*1e3,E/T/1e3,E/c,float(np.median(m))]
def bench(fs,rep=5,sec=1.5):     # every round visits all systems; the order is reversed every other round
    r={k:[] for k in fs}
    for i in range(rep):
        for k in (list(fs) if i%2==0 else list(fs)[::-1]): r[k].append(en(fs[k],sec))
    return {k:dict(ms=round(float(np.median([z[0] for z in v])),4),lo=round(min(z[0] for z in v),4),hi=round(max(z[0] for z in v),4),watt=round(float(np.median([z[1] for z in v])),1),mJ=round(float(np.median([z[2] for z in v])),3),mhz=round(float(np.median([z[3] for z in v])))) for k,v in r.items()}
LNM=[("q","self_attn.q"),("k","self_attn.k"),("v","self_attn.v"),("o","self_attn.o"),("g","mlp.gate"),("u","mlp.up"),("d","mlp.down")]
class LM:                        # the model's own weight file, unchanged; every surrounding operation is a stock PyTorch operation
    def __init__(s,name,systems=("stock","hb"),keep=False):
        from transformers import AutoConfig,AutoTokenizer
        from huggingface_hub import snapshot_download
        from safetensors import safe_open
        s.tok=AutoTokenizer.from_pretrained(name); s.cfg=cfg=AutoConfig.from_pretrained(name); dr=snapshot_download(name,allow_patterns=["*.safetensors","*.json"]); s.dir=dr
        s.H,s.KV,s.d,s.NL=cfg.num_attention_heads,cfg.num_key_value_heads,cfg.hidden_size,cfg.num_hidden_layers; s.th=(getattr(cfg,"rope_parameters",None) or {}).get("rope_theta",None) or getattr(cfg,"rope_theta",1e6); s.CS={}; s.S={k:[{} for _ in range(s.NL)] for k in systems}; s.N=[{} for _ in range(s.NL)]; s.head={}
        where={}
        for f in sorted(os.listdir(dr)):
            if f.endswith(".safetensors"):
                with safe_open(os.path.join(dr,f),"pt") as h:
                    for k in h.keys(): where[k]=f
        hs={f:safe_open(os.path.join(dr,f),"pt",device="cpu") for f in set(where.values())}; get=lambda k: hs[where[k]].get_tensor(k).to(BF).to(dev)
        s.emb=get("model.embed_tokens.weight"); s.nf=get("model.norm.weight"); hw=get("lm_head.weight") if "lm_head.weight" in where else s.emb
        for k in systems: s.head[k]=hw if k=="stock" else prepx(k,hw)
        for i in range(s.NL):
            for a,n in(("n1","input_layernorm"),("n2","post_attention_layernorm"),("qn","self_attn.q_norm"),("kn","self_attn.k_norm")): s.N[i][a]=get(f"model.layers.{i}.{n}.weight")
            for a,n in LNM:
                w=get(f"model.layers.{i}.{n}_proj.weight")
                for k in systems: s.S[k][i][a]=w if k=="stock" else prepx(k,w)
                del w
        torch.cuda.empty_cache()
    def cs(s,L):
        if L not in s.CS: f=1.0/(s.th**(np.arange(0,128,2)/128)); x=np.arange(L)[:,None]*f[None]; s.CS[L]=[torch.cat([t,t],-1).to(BF) for t in(torch.tensor(np.cos(x),dtype=torch.float32).to(dev),torch.tensor(np.sin(x),dtype=torch.float32).to(dev))]
        return s.CS[L]
    def body(s,ids,lin="hb",att="hb"):
        B,L=ids.shape; n=B*L; H,KV=s.H,s.KV; co,si=s.cs(L); x=s.emb[ids.reshape(-1)]; hb=lin!="stock"; g=(lambda t:prepx(lin,t)) if hb else (lambda t:t); f=hlin if hb else F.linear
        nm=lambda t,w:F.rms_norm(t,(t.shape[-1],),w,1e-6); rp=lambda t:t*co+torch.cat((-t[...,64:],t[...,:64]),-1)*si; sp=lambda t:t.view(B,L,-1,D).transpose(1,2).contiguous()
        for N,w in zip(s.N,s.S[lin]):
            z=g(nm(x,N["n1"])); q,k,v=sp(f(z,w["q"])),sp(f(z,w["k"])),sp(f(z,w["v"])); q,k=rp(nm(q,N["qn"])),rp(nm(k,N["kn"])); t=(q.reshape(-1,D),k.reshape(-1,D),v.reshape(-1,D),B,H,KV,L); del q,k,v
            y=flash(*t) if att=="stock" else flash_nocopy(*t) if att=="nocopy" else hatt(att,*t); del t; x=x+f(g(y.view(B,H,L,D).transpose(1,2).reshape(n,-1)),w["o"]); z=g(nm(x,N["n2"])); x=x+f(g(F.silu(f(z,w["g"]))*f(z,w["u"])),w["d"])
        return nm(x,s.nf)
    def out(s,h,lin="hb"):       # logits of the rows h; padded to a multiple of 128 rows (a row never depends on the others)
        n=len(h); m=-n%128; h=torch.cat([h,h[:1].expand(m,-1)]) if m else h; return (hlin(prepx(lin,h),s.head[lin]) if lin!="stock" else F.linear(h,s.head[lin]))[:n]
    def __call__(s,ids,lin="hb",att="hb"): return s.out(s.body(ids,lin,att),lin)
SYS={"stock":("stock","stock"),"nocopy":("stock","nocopy"),"hb":("hb","hb")}
def wiki(tok,split="test"):
    from datasets import load_dataset
    return torch.tensor(tok("\n\n".join(load_dataset("Salesforce/wikitext","wikitext-2-raw-v1",split=split)["text"])).input_ids)
log(gpu=torch.cuda.get_device_name(0),arch=AR,torch=torch.__version__,cuda=torch.version.cuda,driver=sh("nvidia-smi --query-gpu=driver_version,power.limit --format=csv,noheader").strip())

# the Hopper linear kernel: bits against the kernel of the paper (itself checked against FP64), then time against cuBLAS
import signal; signal.alarm(240)      # a kernel that hangs must not keep a paid GPU
import ctypes,torch,time,os,json,statistics as st,torch.nn.functional as F
V=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); PART=os.environ.get("PART","exact"); BF=torch.bfloat16; dev="cuda"; torch.zeros(1,device=dev); torch.manual_seed(0); P=lambda x: ctypes.c_void_p(x.data_ptr()) if x is not None else None
O=ctypes.CDLL(V+"/lin_90.so"); M=ctypes.CDLL(V+"/mod_90.so"); N_=ctypes.CDLL(os.environ.get("SO",V+"/lin90.so")); KS=[int(k) for k in os.environ.get("KS","0,1,2,3,4,5,6,7,8,9,10,11,12,13,14").split(",")]
for l in(O,M,N_): l.hb_stream(ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
def log(**k): print("OP "+json.dumps(k),flush=True)
def prep(x,D=None,kind=0): n,d=x.shape; q=torch.empty(n,d,dtype=BF,device=dev); s=torch.empty(n,device=dev); assert M.hb_prepw(kind,P(x),P(D),P(q),P(s),n,d)==0; return q,s
def old(z,w,t=0): y=torch.empty(len(z[1]),w[0].shape[0],dtype=BF,device=dev); assert O.hb_lin(P(z[0]),P(z[1]),P(w[0]),P(w[1]),P(y),len(z[1]),*w[0].shape,t)==0; return y
def new(z,w,k,y=None):
    y=torch.full((len(z[1]),w[0].shape[0]),7.,dtype=BF,device=dev) if y is None else y; r=N_.hb_lin90(P(z[0]),P(z[1]),P(w[0]),P(w[1]),P(y),len(z[1]),*w[0].shape,k); assert r==0,(r,k); return y
ne=lambda a,b:int((a.view(torch.int16)!=b.view(torch.int16)).sum()); tot=bad=0
for d in((128,1280,1408,2560,5120,9728,12288,17408,40960) if PART=="exact" else ()):
    for n,m in((64,64),(1,520),(7,136),(130,776),(300,256)):
        for kind in("normal","heavy","same","const"):
            x,w=torch.randn(n,d,device=dev),torch.randn(m,d,device=dev)
            if kind=="heavy": x=x*torch.exp(2*torch.randn(n,d,device=dev)); w=w*torch.exp(2*torch.randn(m,d,device=dev))
            if kind=="same": x=w[torch.arange(n,device=dev)%m].clone()
            if kind=="const": x=torch.ones(n,d,device=dev)*torch.rand(n,1,device=dev); w=torch.ones(m,d,device=dev)*torch.rand(m,1,device=dev)
            z,v=prep(x.to(BF)),prep(w.to(BF)); y=old(z,v)
            for k in KS:
                e=ne(new(z,v,k),y); tot+=y.numel(); bad+=e
                if e and bad<4e7: log(differ=e,of=y.numel(),n=n,m=m,d=d,kind=kind,k=k)
if PART=="exact": log(test="Hopper kernel against the paper's kernel",values=tot,bits_that_differ=bad)
def ms(f,sec=.04):
    f(); torch.cuda.synchronize(); t=time.perf_counter(); f(); torch.cuda.synchronize(); n=max(5,min(2000,int(sec/max(time.perf_counter()-t,1e-6)))); v=[]
    for _ in range(3):
        e=[torch.cuda.Event(enable_timing=True) for _ in "ab"]; e[0].record()
        for _ in range(n): f()
        e[1].record(); torch.cuda.synchronize(); v.append(e[0].elapsed_time(e[1])/n)
    return st.median(v)*1e3
rn=lambda n,d: torch.randn(n,d,device=dev).to(BF)
for op,m,d in((("qkv",7168,5120),("o",5120,5120),("gu",34816,5120),("down",5120,17408)) if PART.startswith("time") else ()):
    w=rn(m,d); v=prep(w)
    for n in((1,8,16,32,64) if PART=="time_small" else (512,1024,2048,4096)):
        x=rn(n,d); z=prep(x); y=torch.empty(n,m,dtype=BF,device=dev); s=ms(lambda:F.linear(x,w)); r={}; q={}
        for k in((3,4,10,11,12,13,14) if n<=8 else (3,4,13,14) if n<=64 else (1,3,4,6) if n<=128 else tuple(range(10))+((20,21) if d<=10240 else ())): r[k]=round(ms(lambda:new(z,v,k,y)),1)
        for t_ in((5,6,8,9,11,12,26,28) if n<=32 else (5,6,8) if n<=64 else (0,1,2)): q[t_]=round(ms(lambda:old(z,v,t_)),1)
        g={k:e for k,e in r.items() if k<20}; b,c=min(g,key=g.get),min(q,key=q.get); log(op=op,n=n,cublas_us=round(s,1),old_best=[c,q[c],round(q[c]/s,2)],new_best=[b,g[b],round(g[b]/s,2)],new_all=dict(sorted(r.items(),key=lambda e:e[1])))
if PART.startswith("tab"):
    for m,d in {"tab14":((7168,5120),(5120,5120),(34816,5120),(5120,17408),(151936,5120)),"tab8":((6144,4096),(4096,4096),(24576,4096),(4096,12288),(151936,4096))}[PART]:
        w=rn(m,d); v=prep(w)
        for n in((1,8,16,32,64) if m>1e5 else (1,8,16,24,32,48,64,96,128,192,256,320,384,512,640,768,1024,1536,2048,3072,4096)):
            x=rn(n,d); z=prep(x); y=torch.empty(n,m,dtype=BF,device=dev); s=ms(lambda:F.linear(x,w),.015); ks=(10,12,13,14,3) if n<=8 else (13,14,3,4) if n<=32 else (3,4,1) if n<=96 else (3,4,1,2,8) if n<=192 else (0,1,2,3,5,8,9)
            r={k:round(ms(lambda:new(z,v,k,y),.015),1) for k in ks}; log(m=m,d=d,n=n,cublas=round(s,1),new=r)
print(os.popen("nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv,noheader").read())

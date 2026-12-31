# the Hopper prompt attention: bits against the kernel of the paper, then time against FlashAttention-3
import signal; signal.alarm(240)
import ctypes,torch,time,os,json,statistics as st
V=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); BF=torch.bfloat16; D=128; d="cuda"; L=ctypes.CDLL(V+"/pag_90.so"); A=ctypes.CDLL(os.environ.get("SO",V+"/att90.so")); P=lambda x: ctypes.c_void_p(x.data_ptr()); torch.manual_seed(0); torch.zeros(1,device=d); s_=ctypes.c_void_p(torch.cuda.current_stream().cuda_stream); L.hb_stream(s_); A.hb90_stream(s_)
g=torch.ones(128,dtype=BF,device=d); th=torch.arange(8512,device=d)[:,None]*(1e6**(-torch.arange(0,128,2,device=d)/128)); co,si=[torch.cat([t,t],-1).to(BF) for t in(th.cos(),th.sin())]
A.hb90_shape(int(os.environ.get('SHAPE','-1')))
def ck(r): assert r==0,r
def log(**k): print("OP "+json.dumps(k),flush=True)
def ms(f,sec=.05):
    f(); torch.cuda.synchronize(); t=time.perf_counter(); f(); torch.cuda.synchronize(); n=max(5,min(2000,int(sec/max(time.perf_counter()-t,1e-6)))); v=[]
    for _ in range(3):
        e=[torch.cuda.Event(enable_timing=True) for _ in "ab"]; e[0].record()
        for _ in range(n): f()
        e[1].record(); torch.cuda.synchronize(); v.append(e[0].elapsed_time(e[1])/n)
    return st.median(v)*1e3
c=torch.zeros(3,dtype=torch.int64,device=d); ck(A.hb90_prove(P(c))); torch.cuda.synchronize(); log(test="inline 1/x, sqrt, x/4088 against the library, every float of the range",differ=c.tolist())
from vllm.vllm_flash_attn import flash_attn_varlen_func as FA
bad=tot=0; nbk=700
for H,KV in((32,8),(40,8),(12,2)):
    KO,VO=[torch.zeros(nbk*KV*64,D,dtype=BF,device=d) for _ in "kv"]; ST=torch.zeros(nbk*KV*64,4,device=d)
    for lens in([2]*40,[1,3,64,65,130,300,1000,2047],[128],[700],[8192],[3000,20,129]):
        n=len(lens); nb=(max(lens)+63)//64; bt=(torch.randperm(nbk-1)[:n*nb]+1).view(n,nb).int().to(d)
        def fill(ql,kind):
            pos=torch.cat([torch.arange(l-q,l) for l,q in zip(lens,ql)]).to(d); rq=torch.repeat_interleave(torch.arange(n),torch.tensor(ql)).to(d); slot=bt[rq,pos//64].long()*64+pos%64; N=len(pos); qs=torch.tensor([0]+ql).cumsum(0).int().to(d); ln=torch.tensor(lens).int().to(d); Y=torch.randn(N,(H+2*KV)*128,device=d)
            if kind=="wide": Y=Y*torch.exp(2*torch.randn(N,1,device=d))
            if kind=="alike": Y=Y*.05+torch.randn(1,(H+2*KV)*128,device=d); Y[:,:H*128]=Y[:,H*128:(H+1)*128].repeat(1,H)*(1+(kind=="alike")*3)
            Q=torch.empty(N*H,D,dtype=BF,device=d); Y=Y.to(BF); ck(L.hbp_qkv(P(Y),P(g),P(g),P(co),P(si),P(Q),P(KO),P(VO),P(ST),P(pos),P(slot),N,H,KV)); return Q,qs,ln,N
        for kind in("normal","wide","alike"):
            for ql in(lens,[max(1,l//3) for l in lens]):      # whole prompts, and prompts whose first part is already in the cache
                fill(lens,kind); Q,qs,ln,N=fill(ql,kind); r=[torch.full((N*H,D),7.,dtype=BF,device=d) for _ in "ab"]
                ck(L.hbp_prompt(P(Q),P(KO),P(VO),P(ST),P(r[0]),P(qs),P(ln),P(bt),n,nb,N,H,KV)); ck(A.hbp_prompt90(P(Q),P(KO),P(VO),P(ST),P(r[1]),P(qs),P(ln),P(bt),n,nb,N,H,KV)); e=int((r[0].view(torch.int16)!=r[1].view(torch.int16)).sum()); tot+=r[0].numel(); bad+=e
                if e: log(differ=e,of=r[0].numel(),heads=[H,KV],lens=lens[:8],new=ql[:8],kind=kind,nan=int(r[1].isnan().sum()))
    if H==40:
        for T in(512,1024,2048,4096,8192):
            lens=[T]; n=1; nb=T//64; bt=(torch.randperm(nbk-1)[:nb]+1).view(1,nb).int().to(d); Q,qs,ln,N=fill(lens,"normal"); O=torch.empty(T*H,D,dtype=BF,device=d); q,k,v=[torch.randn(T,h,D,device=d).to(BF) for h in(H,KV,KV)]
            r=dict(old=ms(lambda:ck(L.hbp_prompt(P(Q),P(KO),P(VO),P(ST),P(O),P(qs),P(ln),P(bt),1,nb,N,H,KV))),new=ms(lambda:ck(A.hbp_prompt90(P(Q),P(KO),P(VO),P(ST),P(O),P(qs),P(ln),P(bt),1,nb,N,H,KV))),flash3=ms(lambda:FA(q,k,v,max_seqlen_q=T,cu_seqlens_q=qs,max_seqlen_k=T,cu_seqlens_k=qs,causal=True,fa_version=3)))
            log(prompt=T,us={a:round(b,1) for a,b in r.items()},old_ratio=round(r["old"]/r["flash3"],2),new_ratio=round(r["new"]/r["flash3"],2))
log(test="Hopper prompt attention against the paper's kernel",values=tot,bits_that_differ=bad); print(os.popen("nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv,noheader").read())

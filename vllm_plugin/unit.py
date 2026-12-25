# the paged kernels alone: small shapes, blocking launches, results against a plain layout computed one request at a time
import os,ctypes,sys; os.environ["CUDA_LAUNCH_BLOCKING"]="1"
import torch
BF=torch.bfloat16; D=128; H,KV=16,8; d="cuda"; L=ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),"pag_%d%d.so"%torch.cuda.get_device_capability())); P=lambda x: ctypes.c_void_p(x.data_ptr()); torch.manual_seed(0)
def ck(r,n): print(n,"->",r,flush=True); assert r==0
print("stream",L.hb_stream(ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)))
g=torch.ones(128,dtype=BF,device=d); th=torch.arange(4352,device=d)[:,None]*(1e6**(-torch.arange(0,128,2,device=d)/128)); co,si=[torch.cat([t,t],-1).to(BF) for t in(th.cos(),th.sin())]
nbk=600; KO,VO=[torch.zeros(nbk*KV*64,D,dtype=BF,device=d) for _ in "kv"]; ST=torch.zeros(nbk*KV*64,4,device=d); ck(L.hbp_reserve(32*H,69),"reserve")
def run(lens,ql,bt,Yall):      # one scheduling step: request r has lens[r] tokens in all, the last ql[r] are new
    n=len(lens); nb=bt.shape[1]; pos=torch.cat([torch.arange(l-q,l) for l,q in zip(lens,ql)]).cuda(); rq=torch.repeat_interleave(torch.arange(n),torch.tensor(ql)).cuda(); slot=bt[rq,pos//64].long()*64+pos%64; N=len(pos); qs=torch.tensor([0]+ql).cumsum(0).int().cuda(); ln=torch.tensor(lens).int().cuda()
    Y=torch.cat([Yall[r][l-q:l] for r,(l,q) in enumerate(zip(lens,ql))]); Q,O=[torch.empty(N*H,D,dtype=BF,device=d) for _ in "qo"]
    ck(L.hbp_qkv(P(Y),P(g),P(g),P(co),P(si),P(Q),P(KO),P(VO),P(ST),P(pos),P(slot),N,H,KV),f"qkv N={N}"); m=max(ql)
    if m>1: ck(L.hbp_prompt(P(Q),P(KO),P(VO),P(ST),P(O),P(qs),P(ln),P(bt),n,nb,N,H,KV),"prompt")
    if m==1 or n>1: ck(L.hbp_step(P(Q),P(KO),P(VO),P(ST),P(O),P(qs),P(ln),P(bt),n,nb,H,KV,*((104,1) if n>=16 else (104,4) if n>=4 else (0,2))),"step")
    return O.view(N,H,D),qs.tolist()
torch.cuda.synchronize(); ids=torch.randperm(nbk-1)+1; k=0
def table(n,nb):
    global k; b=torch.zeros(n,68,dtype=torch.int32); b[:,:nb]=ids[k:k+n*nb].view(n,nb); k+=n*nb; return b.cuda()
mk=lambda l: torch.randn(l,(H+2*KV)*128,device=d).to(BF)
for lens in([2]*32,[1,3,64,65,130,300],[700],[1500,20,129]):
    Ys=[mk(l) for l in lens]; n=len(lens); nb=(max(lens)+63)//64; O,q=run(lens,lens,table(n,nb),Ys); one=[run([l],[l],table(1,nb),[Ys[r]])[0] for r,l in enumerate(lens)]; print(lens[:6],"batch = alone:",[bool(torch.equal(O[q[r]:q[r+1]].view(torch.int16),one[r].view(torch.int16))) for r in range(n)][:8])
    b=table(n,nb); half=[max(1,l//2) for l in lens]; A,qa=run(half,half,b,Ys); B,qb=run(lens,[max(1,l-h) for l,h in zip(lens,half)],b,Ys); print("   two chunks = one:",[bool(torch.equal(B[qb[r]:qb[r+1]].view(torch.int16),one[r][-(qb[r+1]-qb[r]):].view(torch.int16))) for r in range(n)][:8])
    if min(lens)>1: b=table(n,nb); s=[l-1 for l in lens]; run(s,s,b,Ys); C,_=run(lens,[1]*n,b,Ys); print("   step = one:",[bool(torch.equal(C[r].view(torch.int16),one[r][-1].view(torch.int16))) for r in range(n)][:8])
    k=0

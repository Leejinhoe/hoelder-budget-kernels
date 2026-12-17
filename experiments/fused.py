# v8 with the serving optimisations vLLM also has: stacked q,k,v and gate,up; fused small operations; a decoding step that can be recorded as a CUDA graph.  Same bits as common8/t10.
exec(open("experiments/common8.py").read())
r_=cc("-o pfus.so kernels/hb_fused.cu")
if r_[1]: log(error=r_[2]); raise SystemExit
if AR=="80" and not os.environ.get("OLD_ATT"):      # attention for whole prompts with fewer instructions, A100 only; same bits
    r_=cc("-o pafast.so kernels/hb_attention_fast.cu"); assert not r_[1],r_; FA=ctypes.CDLL("./pafast.so")
else: FA=None
FU=ctypes.CDLL("./pfus.so"); WR=lambda d,n=4096:(32 if d<=12288 and AR=="80" else 16) if n<=WN else 4 if d<=4096 else 8; WN=128      # warps per row: more when the rows are few (32: the few-row kernels, A100 only)
def merge(m):                    # rows of the stacked matrices are the old rows; nothing is recomputed
    for l in m.S["wb"]:
        if "qkv" not in l:
            for n,ks in(("qkv","qkv"),("gu","gu")): l[n]=(torch.cat([l[k][0] for k in ks]),torch.cat([l[k][1] for k in ks])); [l.pop(k) for k in ks]
def few(n,m,d):                  # tile for the few rows of a decoding step; speed only, never changes a bit
    if AR!="80" or n>32: return 9
    return 5 if m>6144 else 26 if n<=16 or (m<=2560 and d<=6144) else 24 if m<=2560 else 8
def dkern(B,sh):                 # attention kernel of a decoding step: 0 one head per block, 4/8 shared heads, 104/108 shared heads on tensor cores; speed only
    if AR=="80": return 104 if B>=16 else 108 if B>=4 else 0
    return 8 if sh>=4 and B>=16 else 0
def spread(B,Lm):                # A100: (attention kernel, blocks per head) of a decoding step, from the timings of t34; speed only
    if B>=16: return 104,1
    if B>=4: return (104,4) if Lm<=1024 else (108,4) if Lm<=2048 else (108,8)
    return (0,2) if Lm<=1024 else (0,4) if Lm<=2048 else (104,16) if Lm<=3072 else (108,16)
class Fused:
    def __init__(s,m,DS): s.m=m; s.DS=DS; merge(m); s.H,s.KV=m.H,m.KV; s.M=(m.H+2*m.KV)*D; s.tile=None; s.nw=None
    def lin(s,z,w):
        n=len(z[1])
        if T4 and n%128: k=-n%128; z=(torch.cat([z[0],z[0][:1].expand(k,-1)]),torch.cat([z[1],z[1][:1].expand(k)]))      # the plain kernel takes whole tiles of 128 rows; the extra rows are dropped
        return wlin(z,w,few(len(z[1]),*w[0].shape) if s.tile is None and n<=64 else s.tile)[:n]
    def ze(s,n,d): return torch.empty(n,d,dtype=BF,device=dev),torch.empty(n,device=dev)
    def ang(s,x,y,g,k): n,d=x.shape; z=s.ze(n,d); ck(FU.hb_ang(P(x),P(y),P(g),P(s.DS[k]),P(z[0]),P(z[1]),n,d,WR(d,n))); return z
    def mlp(s,i,N_,w,x,y): z=s.lin(s.ang(x,y,N_["n2"],(i,"m")),w["gu"]); n,d=z.shape[0],z.shape[1]//2; q=s.ze(n,d); ck(FU.hb_sgu(P(z),P(s.DS[i,"d"]),P(q[0]),P(q[1]),n,d,WR(d,n))); return s.lin(q,w["d"])
    def og(s,i,O,n,L): d=s.H*D; z=s.ze(n,d); ck(FU.hb_og(P(O),P(s.DS[i,"o"]),P(z[0]),P(z[1]),n,d,L,WR(d,n))); return z
    def full(s,ids,keep=None):   # returns (x, y): the last sum is left to the head, which needs only some rows
        B,L=ids.shape; n=B*L; m,H,KV=s.m,s.H,s.KV; co,si=m.cs(L); x=m.emb[ids.reshape(-1)]; y=None
        for i,(N_,w) in enumerate(zip(m.N,m.S["wb"])):
            Y=s.lin(s.ang(x,y,N_["n1"],(i,"a")),w["qkv"]); Q,O=[torch.empty(B*H*L,D,dtype=BF,device=dev) for _ in "qo"]; KO,VO=[torch.empty(B*KV*L,D,dtype=BF,device=dev) for _ in "kv"]; ST=torch.empty(B*KV*L+64,4,device=dev)
            ck(FU.hb_qkv(P(Y),P(N_["qn"]),P(N_["kn"]),P(co),P(si),P(Q),P(KO),P(VO),P(ST),B,H,KV,L,L)); del Y; ck((FA or FU).hb_attn_only(P(Q),P(O),P(KO),P(VO),P(ST),B*H,B*KV,L)); del Q
            if keep: a,C=keep; C[i][0][a*KV:(a+B)*KV,:L]=KO.view(B*KV,L,D); C[i][1][a*KV:(a+B)*KV,:L]=VO.view(B*KV,L,D); C[i][2][a*KV:(a+B)*KV,:L]=ST[:B*KV*L].view(B*KV,L,4)
            y=s.lin(s.og(i,O,n,L),w["o"]); del O,KO,VO,ST; y=s.mlp(i,N_,w,x,y)
        return x,y
    def head(s,x,y): return s.lin(s.ang(x,y,s.m.nf,(-1,"h")),s.m.head["wb"])
    def first(s,ids,keep=None): B,L=ids.shape; x,y=s.full(ids,keep); r=torch.arange(1,B+1,device=dev)*L-1; return s.head(x[r],y[r])
    def step(s,tok,pos,C,Lm):
        B=len(tok); m,H,KV=s.m,s.H,s.KV; nw,ks=(s.nw,1) if s.nw is not None else spread(B,Lm) if AR=="80" and not os.environ.get("OLD_DEC") else (dkern(B,H//KV),1); co,si=m.cs(Lm); x=m.emb[tok]; y=None
        for i,(N_,w) in enumerate(zip(m.N,m.S["wb"])):
            Y=s.lin(s.ang(x,y,N_["n1"],(i,"a")),w["qkv"]); Q,O=[torch.empty(B*H,D,dtype=BF,device=dev) for _ in "qo"]; c=[P(t) for t in C[i]]; ck(FU.hb_sp(P(Y),P(N_["qn"]),P(N_["kn"]),P(co),P(si),P(Q),*c,P(pos),B,H,KV,Lm)); ck(FU.hb_decode_split(P(Q),*c,P(O),P(pos),B,H,KV,Lm,nw,ks) if ks>1 else FU.hb_decode_shared(P(Q),*c,P(O),P(pos),B,H,KV,Lm,nw) if nw else FU.hb_decode(P(Q),*c,P(O),P(pos),B,H,KV,Lm)); y=s.lin(s.og(i,O,B,1),w["o"]); y=s.mlp(i,N_,w,x,y)
        return s.head(x,y)
    def cache(s,B,Lm): return [[torch.zeros(B*s.KV,Lm,D,dtype=BF,device=dev) for _ in "kv"]+[torch.zeros(B*s.KV,Lm,4,device=dev)] for _ in range(s.m.NL)]
    def graph(s,B,C,Lm):         # the step as a CUDA graph: tok and pos are read from fixed places
        tok=torch.zeros(B,dtype=torch.long,device=dev); pos=torch.zeros(B,dtype=torch.int32,device=dev); m=s.m; m.cs(Lm); s.step(tok,pos,C,Lm); g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            p=ctypes.c_void_p(torch.cuda.current_stream().cuda_stream); [L_.hb_stream(p) for L_ in(MW if T4 else LW,FU)]; lg=s.step(tok,pos,C,Lm); nx=lg.argmax(-1); tok.copy_(nx); pos.add_(1)
        [L_.hb_stream(ctypes.c_void_p(0)) for L_ in(MW if T4 else LW,FU)]; return g,tok,pos,lg

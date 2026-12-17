# the fused path against the unfused v8 path (common8, t10): every logit of a prompt pass and of cached steps
import os
os.environ["PART"]="model"; s=open("experiments/t10_cache.py").read(); s=s[:s.index("hs=lambda x:")]
a='m=W8("Qwen/"+NAME,("stock",)); DS=getD(m,TG)'; assert s.count(a)==1; s=s.replace(a,'m=W8("Qwen/"+NAME,()); DS=getD(m,TG); m.direct("wb",DS)'); exec(s)
a=torch.empty(65536,dtype=BF,device=dev); exec(open("experiments/fused.py").read().split("\n",2)[2]); ck(FU.hb_tsilu(P(a))); x=torch.arange(65536,dtype=torch.int32,device=dev).to(torch.int16).view(BF); b=F.silu(x); ok=~(torch.isnan(a)&torch.isnan(b)); log(silu_values=65536,bits_that_differ=int(((a.view(torch.int16)!=b.view(torch.int16))&ok).sum()))
W_=torch.tensor(wk[:40000],device=dev); R=Run("hb"); ref={}; SZ=((1,2048),(4,1024),(1,128)); st={}
for B,L in SZ: ref[B,L]=m.outw(m.bodyw(W_[:B*L].view(B,L),"wb")).cpu()
def steps(one,start,cache,B,n):
    C=cache(B); tok,pos=start(B,C); o=[]
    for _ in range(n): lg=one(tok,pos,C); o.append(lg.cpu()); tok=lg.argmax(-1); pos=pos+1
    return torch.stack(o)
Lm=768; ps=lambda B:torch.full((B,),512,dtype=torch.int32,device=dev)
def s0(B,C): t=W_[:B*512].view(B,512); h=R.full(t,(0,C)).view(B,512,-1)[:,-1].contiguous(); return R.head(h).argmax(-1),ps(B)
for B in(1,7): st[B]=steps(lambda t,p,C:R.head(R.step(t,p,C,Lm)),s0,lambda B:[[torch.zeros(B*KV,Lm,D,dtype=BF,device=dev) for _ in "kv"]+[torch.zeros(B*KV,Lm,4,device=dev)] for _ in range(m.NL)],B,70)
Z=Fused(m,DS); torch.cuda.empty_cache()
for B,L in SZ: x,y=Z.full(W_[:B*L].view(B,L)); g=Z.head(x,y).cpu(); log(model=TG,prompt=[B,L],logits=g.numel(),bits_that_differ=ne(g,ref[B,L]),sha=sha(g)); del x,y,g
def s1(B,C): return Z.first(W_[:B*512].view(B,512),(0,C)).argmax(-1),ps(B)
for B in(1,7):
    g=steps(lambda t,p,C:Z.step(t,p,C,Lm),s1,lambda B:Z.cache(B,Lm),B,70); C=Z.cache(B,Lm); G,tok,pos,lg=Z.graph(B,C,Lm); t,p=s1(B,C); tok.copy_(t); pos.copy_(p); o=[]
    for _ in range(70): G.replay(); o.append(lg.cpu())
    log(model=TG,cached_steps=70,batch=B,logits=g.numel(),bits_that_differ=ne(g,st[B]),as_graph_bits_that_differ=ne(torch.stack(o),st[B])); del C,G
log(done=True)

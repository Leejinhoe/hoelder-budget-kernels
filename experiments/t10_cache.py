# Log-probabilities of tokens sampled with a KV cache against a fresh full pass over the finished sequences (what a trainer does).
exec(open("experiments/common8.py").read())
r_=cc("-o pdec.so kernels/hb_decode.cu"); log(build_decode=r_[1],err=r_[2][-600:])
if r_[1]: raise SystemExit
DC=ctypes.CDLL("./pdec.so"); PART=os.environ.get("PART","att,model").split(",")
if "att" in PART:                # kernel level: every position of a 1,024- and a 4,096-token sequence, one at a time, against the full causal kernel
    for L,B,H,KV,st in((1024,2,16,8,1),(4096,1,8,2,7)):
        torch.manual_seed(L); q,k,v=rn(B*H*L,D),rn(B*KV*L,D),rn(B*KV*L,D); q[:B*H*L//2]*=6; k[::3]*=4; v[::5]*=30; full=hatt("hb",q,k,v,B,H,KV,L).view(B*H,L,D)
        KO,VO,ST=torch.zeros(B*KV,L,D,dtype=BF,device=dev),torch.zeros(B*KV,L,D,dtype=BF,device=dev),torch.zeros(B*KV,L,4,device=dev); Q,K,V=q.view(B*H,L,D),k.view(B*KV,L,D),v.view(B*KV,L,D); bad=0; c=0
        for t in range(L):
            p=torch.full((B,),t,dtype=torch.int32,device=dev); a,b=K[:,t].contiguous(),V[:,t].contiguous(); ck(DC.hb_kv_put(P(a),P(b),P(KO),P(VO),P(ST),P(p),B,KV,L))
            if t%st==0 or t>L-70: qq=Q[:,t].contiguous(); y=torch.empty(B*H,D,dtype=BF,device=dev); ck(DC.hb_decode(P(qq),P(KO),P(VO),P(ST),P(y),P(p),B,H,KV,L)); bad+=ne(y,full[:,t].contiguous()); c+=y.numel()
        log(test="one query with a cache against the full causal kernel",length=L,values=c,bits_that_differ=bad)
if "model" not in PART: raise SystemExit
NAME=os.environ["MODEL"]; TG=NAME.split("-")[-1]; NT=int(os.environ.get("NT","256")); from datasets import load_dataset
m=W8("Qwen/"+NAME,("stock",)); DS=getD(m,TG); H,KV=m.H,m.KV; nV=len(m.emb)
pr=[m.tok(f"Question: {e['question'].strip()}\nAnswer:").input_ids for e in load_dataset("openai/gsm8k","main",split="test").select(range(24))]; wk=wiki(m.tok).tolist(); G=np.random.default_rng(1); pr+=[wk[i*4000:i*4000+int(G.integers(600,1400))] for i in range(8)]; N=len(pr); n0=[len(p) for p in pr]; up=lambda n:-(-n//128)*128; log(model=NAME,prompts=N,prompt_lengths=n0,new_tokens_each=NT)
nm=lambda t,w:F.rms_norm(t,(t.shape[-1],),w,1e-6)
def noise(t): g=torch.Generator(dev); g.manual_seed(7000+t); return -torch.log(-torch.log(torch.rand(N,nV,device=dev,generator=g).clamp(1e-10,1-1e-7)))       # Gumbel noise of step t: the same for every batch size and system
def lps(lg,tok): f=lg.float(); return torch.stack([F.log_softmax(f/T_,-1).gather(1,tok[:,None])[:,0] for T_ in(1.0,.7)],1)        # log-probability of the token at temperature 1 and 0.7
class Run:                       # one system: prefill, cached steps, full pass
    def __init__(s,k): s.k=k; s.hb=k=="hb"; s.W=m.S["wb" if s.hb else "stock"]; s.g=(lambda key,t:prepw(t,DS[key])) if s.hb else (lambda key,t:t); s.f=s.lin if s.hb else F.linear
    def lin(s,z,w):
        n=len(z[1])
        if T4 and n%128: r=-n%128; z=(torch.cat([z[0],z[0][:1].expand(r,-1)]),torch.cat([z[1],z[1][:1].expand(r)]))
        return wlin(z,w)[:n]
    def head(s,h): return s.f(s.g((-1,"h"),h),m.head["wb" if s.hb else "stock"])
    def ffn(s,i,N_,w,x): z=s.g((i,"m"),nm(x,N_["n2"])); return x+s.f(s.g((i,"d"),F.silu(s.f(z,w["g"]))*s.f(z,w["u"])),w["d"])
    def full(s,ids,keep=None):   # causal pass; keep=(first row, cache) stores the keys and values
        B,L=ids.shape; n=B*L; co,si=m.cs(L); x=m.emb[ids.reshape(-1)]; rp=lambda t:t*co+torch.cat((-t[...,64:],t[...,:64]),-1)*si; sp=lambda t:t.view(B,L,-1,D).transpose(1,2).contiguous()
        for i,(N_,w) in enumerate(zip(m.N,s.W)):
            z=s.g((i,"a"),nm(x,N_["n1"])); q,k,v=sp(s.f(z,w["q"])),sp(s.f(z,w["k"])),sp(s.f(z,w["v"])); q,k=rp(nm(q,N_["qn"])),rp(nm(k,N_["kn"])); t=(q.reshape(-1,D),k.reshape(-1,D),v.reshape(-1,D),B,H,KV,L); del q,k,v
            if keep:
                a,C=keep
                if s.hb: ko,vo=torch.empty_like(t[1]),torch.empty_like(t[2]); st=torch.empty(B*KV*L,4,device=dev); ck(DC.hb_prep_kv(P(t[1]),P(t[2]),P(ko),P(vo),P(st),B*KV,L)); C[i][2][a*KV:(a+B)*KV,:L]=st.view(B*KV,L,4)
                else: ko,vo=t[1],t[2]
                C[i][0][a*KV:(a+B)*KV,:L]=ko.view(B*KV,L,D); C[i][1][a*KV:(a+B)*KV,:L]=vo.view(B*KV,L,D); del ko,vo
            y=hatt("hb",*t) if s.hb else flash(*t); del t; x=x+s.f(s.g((i,"o"),y.view(B,H,L,D).transpose(1,2).reshape(n,-1)),w["o"]); x=s.ffn(i,N_,w,x)
        return nm(x,m.nf)
    def step(s,tok,pos,C,Lm):    # one new token per sequence, each at its own position
        B=len(tok); x=m.emb[tok]; co,si=[t[pos.long()][:,None] for t in m.cs(Lm)]; rp=lambda t:t*co+torch.cat((-t[...,64:],t[...,:64]),-1)*si; sp=lambda t:t.view(B,-1,D); r=torch.arange(B*KV,device=dev); pk=pos.long().repeat_interleave(KV); lu=int(pos.max())+1
        if not s.hb: mask=(torch.arange(lu,device=dev)[None]<=pos[:,None])[:,None,None]
        for i,(N_,w) in enumerate(zip(m.N,s.W)):
            z=s.g((i,"a"),nm(x,N_["n1"])); q,k,v=sp(s.f(z,w["q"])),sp(s.f(z,w["k"])),sp(s.f(z,w["v"])); q,k=rp(nm(q,N_["qn"])),rp(nm(k,N_["kn"]))
            if s.hb: q,k,v=q.contiguous(),k.contiguous(),v.contiguous(); ck(DC.hb_kv_put(P(k),P(v),*[P(t) for t in C[i]],P(pos),B,KV,Lm)); y=torch.empty(B*H,D,dtype=BF,device=dev); ck(DC.hb_decode(P(q),*[P(t) for t in C[i]],P(y),P(pos),B,H,KV,Lm))
            else: C[i][0][r,pk]=k.reshape(-1,D); C[i][1][r,pk]=v.reshape(-1,D); K_,V_=[t[:,:lu].view(B,KV,lu,D).repeat_interleave(H//KV,1) for t in C[i][:2]]; y=F.scaled_dot_product_attention(q[:,:,None],K_,V_,attn_mask=mask)       # what serving code without a custom kernel does
            x=x+s.f(s.g((i,"o"),y.reshape(B,-1)),w["o"]); x=s.ffn(i,N_,w,x)
        return nm(x,m.nf)
def generate(R,bs,keep=0):       # sampled at temperature 1; returns tokens, log-probabilities, the logits of the first prompts, ms per step
    tk=torch.zeros(N,NT,dtype=torch.long,device=dev); lp=torch.zeros(N,NT,2,device=dev); LG=[]; ms=[]
    for a in range(0,N,bs):
        b=min(bs,N-a); Lm=up(max(n0[a:a+b])+NT); C=[[torch.zeros(b*KV,Lm,D,dtype=BF,device=dev) for _ in "kv"]+([torch.zeros(b*KV,Lm,4,device=dev)] if R.hb else []) for _ in range(m.NL)]; h=[]
        for c in range(0,b,4):
            e=min(4,b-c); L=up(max(n0[a+c:a+c+e])); t=torch.zeros(e,L,dtype=torch.long,device=dev)
            for j in range(e): t[j,:n0[a+c+j]]=torch.tensor(pr[a+c+j],device=dev)
            z=R.full(t,(c,C)); h.append(z[torch.tensor([j*L+n0[a+c+j]-1 for j in range(e)],device=dev)])
        h=torch.cat(h); pos=torch.tensor(n0[a:a+b],dtype=torch.int32,device=dev); torch.cuda.synchronize(); t0=time.perf_counter(); el=0.
        for t in range(NT):
            lg=R.head(h); tok=(lg.float()+noise(t)[a:a+b]).argmax(-1); tk[a:a+b,t]=tok; lp[a:a+b,t]=lps(lg,tok)
            if a<keep: LG.append(lg[:keep-a].cpu())
            if t<NT-1:
                torch.cuda.synchronize(); t0=time.perf_counter(); h=R.step(tok,pos,C,Lm); torch.cuda.synchronize(); el+=time.perf_counter()-t0; pos=pos+1
        ms.append(el/(NT-1)*1e3); del C; torch.cuda.empty_cache()
    return tk,lp,(torch.stack(LG,1) if bs>=keep>0 else None),float(np.mean(ms))
def rescore(R,tk,order,bs,keep=0): # a trainer's view: whole sequences, other order, other batch size, no cache
    lp=torch.zeros(N,NT,2,device=dev); LG={}
    for a in range(0,N,bs):
        o=order[a:a+bs]; L=up(max(n0[j] for j in o)+NT); t=torch.zeros(len(o),L,dtype=torch.long,device=dev)
        for c,j in enumerate(o): t[c,:n0[j]]=torch.tensor(pr[j],device=dev); t[c,n0[j]:n0[j]+NT]=tk[j]
        h=R.full(t).view(len(o),L,-1)
        for c,j in enumerate(o):
            lg=R.head(h[c,n0[j]-1:n0[j]-1+NT]); lp[j]=lps(lg,tk[j])
            if j<keep: LG[j]=lg.cpu()
        del h
    return lp,(torch.stack([LG[j] for j in range(keep)]) if keep else None)
hs=lambda x:hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()[:16]; order=sorted(range(N),key=lambda j:(j*7)%N); KP=8; OUT={}
def gap(name,k,a,b): d=(a.double()-b.double()).abs(); log(compare=name,system=k,model=NAME,tokens=a[...,0].numel(),log_probs_that_differ=dict(T1=int((a[...,0]!=b[...,0]).sum()),T07=int((a[...,1]!=b[...,1]).sum())),max_gap=float(d.max()),mean_gap_T1=float(d[...,0].mean()),sequences_with_a_difference=int((a!=b).flatten(1).any(1).sum()))
for k in("stock","hb"):
    if k=="hb": m.S.pop("stock"); m.head.pop("stock"); gc.collect(); torch.cuda.empty_cache(); m.direct("wb",DS)
    R=Run(k); t0=time.time(); tk,lp,LG,ms=generate(R,32,KP); log(generated=k,model=NAME,batch=32,tokens_sha=hs(tk),log_prob_sha=hs(lp),ms_per_step=round(ms,2),seconds=round(time.time()-t0,1),gib=round(torch.cuda.max_memory_allocated()/2**30,1))
    l2,G2=rescore(R,tk,order,4,KP); gap("cached generation (batch 32) against full pass (batch 4, other order)",k,lp,l2); d=LG.view(torch.int16)!=G2.view(torch.int16); log(system=k,model=NAME,logits=d.numel(),logits_that_differ=int(d.sum()),rescored_log_prob_sha=hs(l2)); del G2,LG,d
    l3,_=rescore(R,tk,list(range(N)),1); gap("cached generation (batch 32) against full pass (batch 1)",k,lp,l3)
    t2,p2,_,ms2=generate(R,4); log(system=k,model=NAME,compare="cached generation, batch 32 against batch 4",tokens_that_differ=int((tk!=t2).sum()),sequences_that_split=int((tk!=t2).any(1).sum()),of=N,ms_per_step_batch4=round(ms2,2))
    if torch.equal(tk,t2): gap("cached generation, batch 32 against batch 4",k,lp,p2)
    OUT.update({k+"_tok":tk.cpu().numpy(),k+"_lp":lp.cpu().numpy(),k+"_lp_full":l2.cpu().numpy()})
np.savez(f"out/cache_{TG}_{torch.cuda.get_device_name(0).split()[-1].split('-')[0]}.npz",**OUT); log(done=True)

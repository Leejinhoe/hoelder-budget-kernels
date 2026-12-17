exec(open("experiments/common.py").read())
NAME=os.environ["MODEL"]; TG=NAME.split("-")[-1]; GP=torch.cuda.get_device_name(0).replace("NVIDIA ","").replace("Tesla ","").split("-")[0]; L=2048; SV={}
SUB=os.environ.get("SUB","1")=="1"; PER=int(os.environ.get("PER","50"))
PART=os.environ.get("PART","kl,tasks").split(",")
BK32=[SDPBackend.EFFICIENT_ATTENTION,SDPBackend.MATH]
class Ref:                       # FP32 model from the same weight file; one layer at a time, so that it fits next to nothing else
    def __init__(s,m): s.m=m
    def hidden(s,batches):       # list of [B,L] token tensors -> list of final hidden states on the CPU
        from safetensors import safe_open
        m=s.m; dr=m.dir; wh={}
        for f in sorted(os.listdir(dr)):
            if f.endswith(".safetensors"):
                h=safe_open(os.path.join(dr,f),"pt",device="cpu"); wh.update({k:h for k in h.keys()})
        get=lambda k:wh[k].get_tensor(k).to(dev).float(); X=[m.emb.float()[b.reshape(-1)].cpu() for b in batches]; nm=lambda t,w:F.rms_norm(t,(t.shape[-1],),w,1e-6); H,KV=m.H,m.KV
        rot=lambda t,c,s_:t*c+torch.cat((-t[...,64:],t[...,:64]),-1)*s_; C={}
        for b in batches:
            L_=b.shape[1]
            if L_ not in C: f=1.0/(m.th**(np.arange(0,128,2)/128)); x=np.arange(L_)[:,None]*f[None]; C[L_]=[torch.cat([t,t],-1).to(dev) for t in(torch.tensor(np.cos(x),dtype=torch.float32),torch.tensor(np.sin(x),dtype=torch.float32))]
        for i in range(m.NL):
            p=f"model.layers.{i}."; w={a:get(p+n+"_proj.weight") for a,n in LNM}; N={a:m.N[i][a].float() for a in("n1","n2","qn","kn")}
            for j,b in enumerate(batches):
                B,L_=b.shape; x=X[j].to(dev); co,si=C[L_]; sp=lambda t:t.view(B,L_,-1,D).transpose(1,2); z=nm(x,N["n1"]); q,k,v=sp(F.linear(z,w["q"])),sp(F.linear(z,w["k"])),sp(F.linear(z,w["v"])); q,k=rot(nm(q,N["qn"]),co,si),rot(nm(k,N["kn"]),co,si)
                with sdpa_kernel(BK32): y=F.scaled_dot_product_attention(q,k.repeat_interleave(H//KV,1),v.repeat_interleave(H//KV,1),is_causal=True)
                x=x+F.linear(y.transpose(1,2).reshape(B*L_,-1),w["o"]); z=nm(x,N["n2"]); x=x+F.linear(F.silu(F.linear(z,w["g"]))*F.linear(z,w["u"]),w["d"]); X[j]=x.cpu()
            del w
        return [nm(x.to(dev),m.nf.float()).cpu() for x in X]
G=np.random.default_rng(0); ci=lambda d:[float(t) for t in np.quantile(d[G.integers(0,len(d),(20000,len(d)))].mean(1),[.025,.975])]
m=LM("Qwen/"+NAME,("stock",)); emb=m.emb
if "kl" in PART:
    ids=wiki(m.tok); NW=len(ids)//L; NW=min(NW,int(os.environ.get("NW","999"))); X=ids[:NW*L].view(NW,L).to(dev); t0=time.time(); H32=Ref(m).hidden([X[i:i+4] for i in range(0,NW,4)]); H32=torch.cat(H32).view(NW,L,-1); hw=m.head["stock"].float(); log(reference="FP32",windows=NW,seconds=round(time.time()-t0,1))
    if TG=="1.7B":               # the reference code against the Transformers FP32 model
        from transformers import AutoModelForCausalLM
        h=AutoModelForCausalLM.from_pretrained("Qwen/"+NAME,dtype=torch.float32,attn_implementation="sdpa").to(dev).eval(); z=h.model(input_ids=X[:1],use_cache=False).last_hidden_state[0]; r=H32[0].to(dev); log(reference_against_transformers=float((z-r).norm()/z.norm())); del h,z,r
    T={}
    def score(nm_,f):
        rows=[]
        for w in range(NW):
            y=X[w,1:]; h=H32[w].to(dev); lg=None if f is None else f(X[w:w+1]); r=[0.]*5
            for a in range(0,L-1,256):
                b=min(a+256,L-1); R=torch.log_softmax(F.linear(h[a:b],hw).double(),-1); Q=R if lg is None else torch.log_softmax(lg[a:b].double(),-1); tr=R.argmax(-1); tq=Q.argmax(-1); r[0]-=float(Q.gather(1,y[a:b,None]).sum()); r[1]+=float((R.exp()*(R-Q)).sum()); r[2]+=int((tr!=tq).sum()); r[3]+=int((tq==y[a:b]).sum()); r[4]=max(r[4],float((R-Q).gather(1,y[a:b,None]).abs().max()))
            rows.append([t/(L-1) for t in r[:4]]+[r[4]])
        T[nm_]=np.array(rows); A=T[nm_]; e=dict(system=nm_,model=NAME,tokens=NW*(L-1),ppl=round(float(np.exp(A[:,0].mean())),5),kl=float(A[:,1].mean()),top1_changed=round(float(A[:,2].mean()),6),next_token_accuracy=round(float(A[:,3].mean()),6))
        if "fp32" in T: e["loss_minus_fp32_ci"]=ci(A[:,0]-T["fp32"][:,0])
        if "stock" in T and nm_!="stock": e["kl_minus_stock_ci"]=ci(A[:,1]-T["stock"][:,1]); e["loss_minus_stock_ci"]=ci(A[:,0]-T["stock"][:,0])
        if "hb" in T and nm_!="hb": e["kl_minus_hb_ci"]=ci(A[:,1]-T["hb"][:,1]); e["windows_kl_above_hb"]=int((A[:,1]>T["hb"][:,1]).sum())
        log(**e)
    score("fp32",None); score("stock",lambda x:m(x,"stock","stock"))
    if SUB: score("hb_att",lambda x:m(x,"stock","hb")); del m; gc.collect(); torch.cuda.empty_cache()
    for g in("hb","max","int8"):
        m=LM("Qwen/"+NAME,(g,)); score(g,lambda x:m(x,g,g))
        if g=="hb" and SUB: score("hb_lin",lambda x:m(x,"hb","stock")); 
        del m; gc.collect(); torch.cuda.empty_cache()
    np.savez(f"out/kl_{TG}_{GP}.npz",**T); del H32,hw
if "tasks" in PART:
    from datasets import load_dataset
    if "m" not in globals(): m=LM("Qwen/"+NAME,("stock",))
    tok=m.tok; Q=[]
    d=load_dataset("cais/mmlu","all",split="test"); cnt={}
    for e in d:
        s=e["subject"]; cnt[s]=cnt.get(s,0)+1
        if cnt[s]<=PER: Q.append(("mmlu",f"The following is a multiple choice question about {s.replace('_',' ')}.\n\n{e['question'].strip()}\n"+"".join(f"{c}. {t}\n" for c,t in zip("ABCD",e["choices"]))+"Answer:",e["answer"],4))
    for e in load_dataset("allenai/ai2_arc","ARC-Challenge",split="test"):
        lb=e["choices"]["label"]; n=len(lb); Q.append(("arc",f"The following is a multiple choice question about science.\n\n{e['question'].strip()}\n"+"".join(f"{c}. {t}\n" for c,t in zip("ABCDE",e["choices"]["text"]))+"Answer:",lb.index(e["answerKey"]),n))
    IT=[tok(q[1]).input_ids[-1024:] for q in Q]; LT=torch.tensor([tok(" "+c).input_ids[0] for c in "ABCDE"],device=dev); kind=np.array([q[0]=="arc" for q in Q]); gold=np.array([q[2] for q in Q]); nc=np.array([q[3] for q in Q]); order=sorted(range(len(Q)),key=lambda i:(len(IT[i]),i)); log(questions=dict(mmlu=int((~kind).sum()),arc=int(kind.sum())),ids=hashlib.sha256(json.dumps(IT).encode()).hexdigest()[:16],letters=LT.tolist())
    def packs(bs): return [order[i:i+bs] for i in range(0,len(order),bs)]
    def toks(p): l=-(-max(len(IT[i]) for i in p)//128)*128; t=torch.zeros(len(p),l,dtype=torch.long); [t[j].__setitem__(slice(0,len(IT[i])),torch.tensor(IT[i])) for j,i in enumerate(p)]; return t.to(dev),[j*l+len(IT[i])-1 for j,i in enumerate(p)]
    def ans(lg): z=lg.copy(); z[np.arange(5)[None,:]>=nc[:,None]]=-1e9; return z.argmax(1)
    ANS={}
    def put(nm_,lg): ANS[nm_]=lg; p=ans(lg); log(task=nm_,model=NAME,mmlu=round(float((p==gold)[~kind].mean()),5),arc=round(float((p==gold)[kind].mean()),5),sha=hashlib.sha256(lg.astype(np.float32).tobytes()).hexdigest()[:16])
    def solve(sy,bs):
        lg=np.zeros((len(Q),5),np.float32)
        for p in packs(bs): t,ix=toks(p); h=m.body(t,*SYS[sy])[torch.tensor(ix,device=dev)]; lg[p]=m.out(h,SYS[sy][0])[:,LT].float().cpu().numpy()
        return lg
    def flips(a,b): x,y=ANS[a],ANS[b]; log(compare=[a,b],model=NAME,answers_changed=dict(mmlu=int((ans(x)!=ans(y))[~kind].sum()),arc=int((ans(x)!=ans(y))[kind].sum())),scores_changed=int((x!=y).any(1).sum()),of=len(Q))
    if not T4:
        pk=packs(8); tt=[toks(p) for p in pk]; H_=Ref(m).hidden([t for t,_ in tt]); hw=m.emb.float(); lg=np.zeros((len(Q),5),np.float32)
        for p,(t,ix),h in zip(pk,tt,H_): lg[p]=F.linear(h[torch.tensor(ix)].to(dev),hw)[:,LT].cpu().numpy()
        put("fp32",lg); del H_,hw
    for sy in("stock","hb"):
        if sy=="hb": del m; gc.collect(); torch.cuda.empty_cache(); m=LM("Qwen/"+NAME,("hb",))
        put(sy+"_b16",solve(sy,16))
        put(sy+"_b4",solve(sy,4)); flips(sy+"_b16",sy+"_b4")
        if not T4: flips("fp32",sy+"_b16")
    np.savez(f"out/tasks_{TG}_{GP}.npz",gold=gold,kind=kind,nc=nc,**ANS); del m
log(done=True)

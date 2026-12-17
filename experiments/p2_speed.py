exec(open("experiments/common.py").read())
NAME=os.environ["MODEL"]; TG=NAME.split("-")[-1]; big=T4 and TG=="4B"
def hf(m):                       # the untouched Transformers model on the same weight tensors
    from transformers import AutoModelForCausalLM
    with torch.device("meta"): h=AutoModelForCausalLM.from_config(m.cfg,dtype=BF,attn_implementation="sdpa")
    sd={"model.embed_tokens.weight":m.emb,"lm_head.weight":m.head["stock"],"model.norm.weight":m.nf}
    for i in range(m.NL):
        p=f"model.layers.{i}."; sd.update({p+"input_layernorm.weight":m.N[i]["n1"],p+"post_attention_layernorm.weight":m.N[i]["n2"],p+"self_attn.q_norm.weight":m.N[i]["qn"],p+"self_attn.k_norm.weight":m.N[i]["kn"],**{p+n+"_proj.weight":m.S["stock"][i][a] for a,n in LNM}})
    r=h.load_state_dict(sd,strict=False,assign=True); assert not r.missing_keys and not r.unexpected_keys,r; h.model.rotary_emb=type(h.model.rotary_emb)(m.cfg).to(dev); return h.eval()
SZ=((1,1024),(1,2048),(4,1024),(1,4096)); names=("stock","nocopy","hb")
CL=(("default","nvidia-smi -rgc"),("lock900","nvidia-smi -lgc 900,900"))
if os.environ.get("DEFONLY")=="1": CL=CL[:1]
if T4: CL=CL[:1]; SZ=SZ[:3]       # short run on Turing: whole model only
def peak(f): torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); b=torch.cuda.memory_allocated(); f(); torch.cuda.synchronize(); return round((torch.cuda.max_memory_allocated()-b)/2**20,1)
if not big:
    m=LM("Qwen/"+NAME,("stock","hb")); ids=wiki(m.tok); h=hf(m); x=ids[:1024].view(1,-1).to(dev); p,q=m(x,"stock","stock"),h(input_ids=x,use_cache=False).logits[0]; log(check_stock_against_transformers=dict(largest_difference=float((p.float()-q.float()).abs().max()),top1_same=float((p.argmax(-1)==q.argmax(-1)).float().mean()))); del p,q
    log(weights_GB=dict(stock=round(sum(t.numel()*2 for l in m.S["stock"] for t in l.values())/2**30,3),hb=round(sum(t[0].numel()*2+t[1].numel()*4 for l in m.S["hb"] for t in l.values())/2**30,3)))
    for tag,cmd in CL:
        sh(cmd); time.sleep(2)
        for B,L in SZ:
            x=ids[:B*L].view(B,L).to(dev); fs={k:(lambda k=k:m(x,*SYS[k])) for k in names}
            def fh():
                with sdpa_kernel(BK): return h(input_ids=x,use_cache=False).logits
            fs["hf"]=fh; pk={k:peak(f) for k,f in fs.items()}; r=bench(fs,rep=3 if T4 or tag!='default' else 5); s=r["stock"]; log(model=NAME,clock=tag,size=[B,L],res=r,ratio={k:round(v["ms"]/s["ms"],4) for k,v in r.items()},ratio_nocopy=round(r["hb"]["ms"]/r["nocopy"]["ms"],4),energy_ratio={k:round(v["mJ"]/s["mJ"],4) for k,v in r.items()},peak_MB=pk)
    if T4: log(done=True); raise SystemExit
    # time by part, GPU events, 1 x 2048
    EV=[]; ON=[False]
    def wrap(f,name):
        def g(*a,**k):
            if not ON[0]: return f(*a,**k)
            s,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True); s.record(); y=f(*a,**k); e.record(); EV.append((name(*a,**k),s,e)); return y
        return g
    F.linear=wrap(F.linear,lambda x,w,*a:"lm_head" if w.shape[0]>1e5 else "linear"); hlin=wrap(hlin,lambda z,w:"lm_head" if w[0].shape[0]>1e5 else "linear"); prepx=wrap(prepx,lambda *a:"grid"); hatt=wrap(hatt,lambda *a:"attention"); flash=wrap(flash,lambda *a:"attention"); flash_nocopy=wrap(flash_nocopy,lambda *a:"attention")
    for tag,cmd in CL:
        sh(cmd); time.sleep(2); x=ids[:2048].view(1,2048).to(dev); o={}
        for k in names:
            f=lambda:m(x,*SYS[k]); en(f,.5); a={}
            for _ in range(10):
                EV.clear(); ON[0]=True; s0,e0=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True); s0.record(); f(); e0.record(); torch.cuda.synchronize(); ON[0]=False; t=s0.elapsed_time(e0); a["total"]=a.get("total",0)+t/10; u=0
                for n_,p,q in EV: z=p.elapsed_time(q); u+=z; a[n_]=a.get(n_,0)+z/10
                a["other PyTorch operations"]=a.get("other PyTorch operations",0)+(t-u)/10
            o[k]={n_:round(v,2) for n_,v in a.items()}
        log(parts=tag,model=NAME,ms=o)
    H,KV,d=m.H,m.KV,m.d; ff=m.cfg.intermediate_size; del m,h; gc.collect(); torch.cuda.empty_cache()
    for tag,cmd in CL:
        sh(cmd); time.sleep(2)
        for B,L in SZ+((4,2048),)+(() if T4 else ((1,8192),)):
            q,k,v=rn(H*B*L,D),rn(KV*B*L,D),rn(KV*B*L,D); t=(q,k,v,B,H,KV,L); r=bench({"stock":lambda:flash(*t),"nocopy":lambda:flash_nocopy(*t),"hb":lambda:hatt("hb",*t)},rep=3,sec=.5); log(attention=[B,L],heads=[H,KV],clock=tag,res=r,hb_over={z:round(r["hb"]["ms"]/r[z]["ms"],4) for z in("stock","nocopy")}); del q,k,v,t
        for n,m_,d_ in((2048,H*128,d),(2048,KV*128,d),(2048,d,H*128),(2048,ff,d),(2048,d,ff),(1024,151936,d)):
            x,w=rn(n,d_),rn(m_,d_); a,b=prepx("hb",x),prepx("hb",w); r=bench({"cublas":lambda:F.linear(x,w),"hb":lambda:hlin(a,b),"hb_with_grid":lambda:hlin(prepx("hb",x),b)},rep=3,sec=.5); log(linear=[n,m_,d_],clock=tag,res=r,hb_over_cublas=round(r["hb"]["ms"]/r["cublas"]["ms"],4),with_grid=round(r["hb_with_grid"]["ms"]/r["cublas"]["ms"],4)); del x,w,a,b
else:                            # T4 holds one copy of the 4B weights at a time
    R={}
    for sy in("stock","hb"):
        gc.collect(); torch.cuda.empty_cache(); m=LM("Qwen/"+NAME,(sy,)); ids=wiki(m.tok)
        for B,L in SZ[:3]: x=ids[:B*L].view(B,L).to(dev); R.setdefault((B,L),{}).update(bench({k:(lambda k=k:m(x,*SYS[k])) for k in SYS if SYS[k][0]==sy and k!="nocopy"},rep=3))
        del m
    for (B,L),r in R.items(): log(model=NAME,clock="default",size=[B,L],res=r,ratio={k:round(v["ms"]/r["stock"]["ms"],4) for k,v in r.items()})
sh("nvidia-smi -rgc"); log(done=True)

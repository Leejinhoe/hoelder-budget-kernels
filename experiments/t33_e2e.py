# whole requests on the fused path: read B prompts of L tokens into the cache, then write 256 tokens each (greedy, CUDA graph, every token read back).  Then the same logits against one full pass.
exec(open("experiments/fused.py").read())
med=lambda v: float(np.median(v)); N=256
for NAME in os.environ.get("MODELS","Qwen3-1.7B,Qwen3-4B").split(","):
    TG=NAME.split("-")[-1]; m=W8("Qwen/"+NAME,()); DS=getD(m,TG); m.direct("wb",DS); Z=Fused(m,DS); gc.collect(); torch.cuda.empty_cache(); W_=torch.tensor(json.load(open(f"out/prompts_{TG}.json"))["wiki"],device=dev)
    for c_ in os.environ.get("CLOCKS","default").split(","):
        sh("nvidia-smi "+("-rgc" if c_=="default" else "-lgc 900,900")); time.sleep(1)
        for B,L in((1,512),(1,1024),(1,2048),(1,4096),(4,4096)):
            Lm=L+N; C=Z.cache(B,Lm); G,tok,pos,lg=Z.graph(B,C,Lm); ids=W_[:B*L].view(B,L); v=[]; fi=[]; out=None
            for k in range(6):
                torch.cuda.synchronize(); t0=time.perf_counter(); f=Z.first(ids,(0,C)).argmax(-1); tok.copy_(f); pos.fill_(L); o=[f.cpu()]; fi.append((time.perf_counter()-t0)*1e3)
                for _ in range(N-1): G.replay(); o.append(tok.cpu())
                v.append((time.perf_counter()-t0)*1e3); o=torch.stack(o,1); assert out is None or torch.equal(out,o); out=o
            v,fi=v[1:],fi[1:]; r=dict(e2e="prompt and 256 tokens",system="hb_fused",model=NAME,clock=c_,size=[B,L],ms=round(med(v),1),lo=round(min(v),1),hi=round(max(v),1),first_token_ms=round(med(fi),2),mhz=clk())
            # bits: the logits of every written token against one pass over prompt and answer
            f0=Z.first(ids,(0,C)); tok.copy_(f0.argmax(-1)); pos.fill_(L); st_=[f0.clone()]
            for _ in range(N-1): G.replay(); st_.append(lg.clone())
            x,y=Z.full(torch.cat([ids,out.to(dev)],1)); bad=tot=0
            for a in range(B):
                q=a*Lm+torch.arange(L-1,Lm-1,device=dev); h=Z.head(x[q],y[q]); g=torch.stack([s_[a] for s_ in st_]); bad+=ne(h,g); tot+=g.numel()
            log(**r,logits=tot,logits_that_differ_from_one_full_pass=bad,tokens_sha=sha(out)); del C,G,st_,x,y; torch.cuda.empty_cache()
    sh("nvidia-smi -rgc"); del m,Z; gc.collect(); torch.cuda.empty_cache()
log(done=True)

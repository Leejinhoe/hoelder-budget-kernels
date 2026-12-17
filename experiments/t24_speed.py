# speed of the fused path: first token of a prompt, and one more token (CUDA graph), the cases of t14/t15.  env CLOCKS, TILES
exec(open("experiments/fused.py").read())
med=lambda v: float(np.median(v)); CL=os.environ.get("CLOCKS","default").split(","); TL=[None if t=="" else int(t) for t in os.environ.get("TILES","").split(",")]
for NAME in os.environ.get("MODELS","Qwen3-1.7B,Qwen3-4B").split(","):
    TG=NAME.split("-")[-1]; m=W8("Qwen/"+NAME,()); DS=getD(m,TG); m.direct("wb",DS); Z=Fused(m,DS); gc.collect(); torch.cuda.empty_cache(); W_=torch.tensor(json.load(open(f"out/prompts_{TG}.json"))["wiki"],device=dev)
    for c_ in CL:
        sh("nvidia-smi "+("-rgc" if c_=="default" else "-lgc 900,900")); time.sleep(1); Z.first(W_[:4096].view(4,1024)).cpu()
        for B,L in((1,1024),(1,2048),(4,1024),(1,4096)):
            for ti in TL:
                Z.tile=ti; v=[]
                for _ in range(11): torch.cuda.synchronize(); t0=time.perf_counter(); Z.first(W_[:B*L].view(B,L)).argmax(-1).cpu(); v.append((time.perf_counter()-t0)*1e3)
                v=v[1:]; log(speed="read a prompt and give one token",system="hb_fused",model=NAME,clock=c_,size=[B,L],tile=ti,ms=round(med(v),2),lo=round(min(v),2),hi=round(max(v),2),mhz=clk())
        for B in(1,8,32):
            for ti in TL:
                Z.tile=ti; Lm=-(-(512+129)//128)*128; C=Z.cache(B,Lm); G,tok,pos,lg=Z.graph(B,C,Lm); v=[]
                for _ in range(3):
                    f=torch.cat([Z.first(W_[a*512:min(B,a+8)*512].view(-1,512),(a,C)) for a in range(0,B,8)]).argmax(-1); tok.copy_(f); pos.fill_(512); torch.cuda.synchronize(); t0=time.perf_counter()
                    for _ in range(128): G.replay(); tok.cpu()
                    v.append((time.perf_counter()-t0)*1e3/128)
                log(speed="one more token per sequence",system="hb_fused",model=NAME,clock=c_,batch=B,prompt=512,tile=ti,ms=round(med(v),3),lo=round(min(v),3),hi=round(max(v),3)); del C,G; torch.cuda.empty_cache()
    sh("nvidia-smi -rgc"); del m,Z; gc.collect(); torch.cuda.empty_cache()
log(done=True)

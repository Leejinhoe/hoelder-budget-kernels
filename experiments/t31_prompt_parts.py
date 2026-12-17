# GPU time per kernel while reading a prompt, fused path; and the attention kernel against PyTorch's Flash call on the same sizes
exec(open("experiments/fused.py").read())
from torch.profiler import profile,ProfilerActivity
for NAME in os.environ.get("MODELS","Qwen3-4B").split(","):
    TG=NAME.split("-")[-1]; m=W8("Qwen/"+NAME,()); DS=getD(m,TG); m.direct("wb",DS); Z=Fused(m,DS); gc.collect(); torch.cuda.empty_cache(); W_=torch.tensor(json.load(open(f"out/prompts_{TG}.json"))["wiki"],device=dev)
    for B,L in((1,2048),(4,1024),(1,4096)):
        Z.first(W_[:B*L].view(B,L)); torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA,ProfilerActivity.CPU]) as pf: Z.first(W_[:B*L].view(B,L)).argmax(-1).cpu()
        pf.export_chrome_trace("/tmp/tr.json"); G={}
        for x in json.load(open("/tmp/tr.json"))["traceEvents"]:
            if x.get("cat")=="kernel": g=G.setdefault(x["name"][:60],[0,0.]); g[0]+=1; g[1]+=x["dur"]/1e3
        log(prompt_parts=TG,size=[B,L],gpu_ms=round(sum(b for _,b in G.values()),2),parts={k:[a,round(b,2)] for k,(a,b) in sorted(G.items(),key=lambda z:-z[1][1])[:10]})
        H,KV=m.H,m.KV; q,k,v=rn(B*H*L,D),rn(B*KV*L,D),rn(B*KV*L,D); r={}
        for n_,f in(("hb",lambda:hatt("hb",q,k,v,B,H,KV,L)),("flash",lambda:flash(q,k,v,B,H,KV,L))):
            [f() for _ in range(3)]; torch.cuda.synchronize(); t=time.perf_counter(); [f() for _ in range(20)]; torch.cuda.synchronize(); r[n_]=round((time.perf_counter()-t)*50,3)
        log(attention_ms_per_layer=r,size=[B,L]); del q,k,v
log(done=True)

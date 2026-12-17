# vLLM (own environment /content/vl): log-probabilities while generating against its own scoring pass, and speed.  VLLM_BATCH_INVARIANT=1 turns its bit-fixed mode on.
import os,json,time,subprocess,statistics as st
import numpy as np
NAME=os.environ["MODEL"]; TG=NAME.split("-")[-1]; BI=os.environ.get("VLLM_BATCH_INVARIANT","0")=="1"; K="vllm_bi" if BI else "vllm"; PART=os.environ.get("PART","prob,speed").split(",")
def log(**k): print("OP "+json.dumps(k),flush=True)
def sh(c): return subprocess.run(c,shell=True,capture_output=True,text=True).stdout.strip()
if __name__=="__main__":
    from vllm import LLM,SamplingParams; import vllm,torch
    J=json.load(open(f"out/prompts_{TG}.json")); pr,wk=J["prompts"],J["wiki"]; N=len(pr); NT=256
    m=LLM("Qwen/"+NAME,dtype="bfloat16",max_model_len=4352,gpu_memory_utilization=.85,enable_prefix_caching=False,max_num_batched_tokens=8192,max_num_seqs=32,seed=0); log(system=K,model=NAME,vllm=vllm.__version__,torch=torch.__version__)
    T=lambda p:[{"prompt_token_ids":x} for x in p]
    if "prob" in PART or "cross" in PART:
        def gen(bs):
            tk=np.zeros((N,NT),np.int64); lp=np.zeros((N,NT),np.float64)
            for a in range(0,N,bs):
                for j,o in enumerate(m.generate(T(pr[a:a+bs]),[SamplingParams(temperature=1.,max_tokens=NT,ignore_eos=True,logprobs=0,seed=100+i,detokenize=False) for i in range(a,min(N,a+bs))],use_tqdm=False)):
                    c=o.outputs[0]; tk[a+j]=c.token_ids; lp[a+j]=[d[t].logprob for d,t in zip(c.logprobs,c.token_ids)]
            return tk,lp
        def score(tk,bs,order):
            lp=np.zeros((N,NT),np.float64)
            for a in range(0,N,bs):
                o=order[a:a+bs]
                for j,r in zip(o,m.generate(T([pr[j]+tk[j].tolist() for j in o]),SamplingParams(temperature=0.,max_tokens=1,prompt_logprobs=0,detokenize=False),use_tqdm=False)): lp[j]=[r.prompt_logprobs[len(pr[j])+t][int(tk[j,t])].logprob for t in range(NT)]
            return lp
        def cmp_(n,a,b): d=np.abs(a-b); log(compare=n,system=K,model=NAME,tokens=a.size,log_probs_that_differ=int((a!=b).sum()),mean_gap=float(d.mean()),max_gap=float(d.max()),ratio_off_by_10_percent=int((np.abs(np.exp(b-a)-1)>.1).sum()))
        order=sorted(range(N),key=lambda j:(j*7)%N)
        if "cross" in PART:      # the tokens and scores the same system wrote on the L4: the same scoring pass here, same batches and order
            z=np.load(f"out/{K}_{TG}_L4.npz"); cmp_("scoring pass on the L4 against the same scoring pass here",z["lp_own_score"],score(z["tok"],4,order)); cmp_("generation on the L4 against a scoring pass here",z["lp"],score(z["tok"],1,list(range(N))))
    if "prob" in PART:
        tk,lp=gen(32); t4,l4=gen(4); s4=score(tk,4,order); s1=score(tk,1,list(range(N)))
        cmp_("generation (batch 32) against its own scoring pass (batch 4, other order)",lp,s4); cmp_("generation (batch 32) against its own scoring pass (batch 1)",lp,s1); cmp_("its own scoring pass, batch 4 against batch 1",s4,s1)
        log(compare="generation, batch 32 against batch 4",system=K,model=NAME,sequences_that_split=int((tk!=t4).any(1).sum()),of=N,log_probs_that_differ=int((lp!=l4).sum())); np.savez(f"out/{K}_{TG}.npz",tok=tk,lp=lp,lp_own_score=s4)
    if "e2e" in PART:        # whole requests: B prompts of L tokens, 256 tokens written for each, from the call to the last token
        def e2(B,L,n): p=T([wk[i*L:i*L+L] for i in range(B)]); s=SamplingParams(temperature=0.,max_tokens=n,ignore_eos=True,detokenize=False); t=time.perf_counter(); o=m.generate(p,s,use_tqdm=False); t=(time.perf_counter()-t)*1e3; assert all(len(x.outputs[0].token_ids)==n for x in o); return t
        for ck,c in[z for z in(("default","-rgc"),("lock900","-lgc 900,900")) if z[0] in os.environ.get("CLOCKS","default").split(",")]:
            sh("nvidia-smi "+c); time.sleep(1); e2(1,1024,64)
            for B,L in((1,512),(1,1024),(1,2048),(1,4096),(4,4096)):
                f=[e2(B,L,1) for _ in range(6)][1:]; v=[e2(B,L,256) for _ in range(6)][1:]; log(e2e="prompt and 256 tokens",system=K,model=NAME,clock=ck,size=[B,L],ms=round(st.median(v),1),lo=round(min(v),1),hi=round(max(v),1),first_token_ms=round(st.median(f),2),mhz=sh("nvidia-smi --query-gpu=clocks.sm --format=csv,noheader"))
        sh("nvidia-smi -rgc")
    if "speed" in PART:
        def run(B,L,n): p=T([wk[i*L:i*L+L] for i in range(B)]); s=SamplingParams(temperature=0.,max_tokens=n,ignore_eos=True,detokenize=False); t=time.perf_counter(); m.generate(p,s,use_tqdm=False); return (time.perf_counter()-t)*1e3
        for ck,c in[z for z in(("default","-rgc"),("lock900","-lgc 900,900")) if z[0] in os.environ.get("CLOCKS","default,lock900").split(",")]:
            sh("nvidia-smi "+c); time.sleep(1); run(4,1024,8)
            for B,L in((1,1024),(1,2048),(4,1024),(1,4096)): v=[run(B,L,1) for _ in range(11)][1:]; log(speed="read a prompt and give one token",system=K,model=NAME,clock=ck,size=[B,L],ms=round(st.median(v),2),lo=round(min(v),2),hi=round(max(v),2),mhz=sh("nvidia-smi --query-gpu=clocks.sm --format=csv,noheader"))
            for B in(1,8,32):
                v=[]
                for _ in range(3): a=st.median([run(B,512,1) for _ in range(3)]); v.append((run(B,512,129)-a)/128)
                log(speed="one more token per sequence",system=K,model=NAME,clock=ck,batch=B,prompt=512,ms=round(st.median(v),3),lo=round(min(v),3),hi=round(max(v),3))
        sh("nvidia-smi -rgc")
    log(done=True)

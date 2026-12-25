# Every system inside vLLM, one script, same settings, same prompts.  SYS_: vllm | vllm_bi | hb | vllm64 (default vLLM with 64-token KV blocks) | bitexact | bitexact_int8 | vllm032
import os,json,time,subprocess,statistics as st,hashlib
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); TOP=os.path.dirname(HERE); NAME=os.environ["MODEL"]; TG=NAME.split("-")[-1]; K=os.environ["SYS_"]; PART=os.environ.get("PART","bits,speed,e2e").split(","); CK=os.environ.get("CLOCKS","default").split(",")
if K=="hb": os.environ["HB"]="1"; os.environ["HB_D"]=f"{TOP}/constants/D_{TG}.npz"; os.environ["HB_DIR"]=HERE
if K.startswith("vllm_bi"): os.environ["VLLM_BATCH_INVARIANT"]="1"
if K=="vllm_bi_common": os.environ["FORCE_FAMILY"]="ada"      # the L4 tile table on every GPU, so that the bits agree across GPU types
def log(**k): print("OP "+json.dumps(dict(k,system=K,model=os.environ.get("LABEL",NAME))),flush=True)
def sh(c): return subprocess.run(c,shell=True,capture_output=True,text=True).stdout.strip()
if __name__=="__main__":
    from vllm import LLM,SamplingParams; import vllm,torch
    J=json.load(open(f"{TOP}/out/prompts_{TG}.json")); V_=int(os.environ.get("VOCAB","0")); f_=lambda x:[t%V_ for t in x] if V_ else x; pr,wk=[f_(p) for p in J["prompts"]],f_(J["wiki"]); N=len(pr); NT=256
    kw=dict(dtype="bfloat16",max_model_len=4352,gpu_memory_utilization=float(os.environ.get("MEM",".8")),enable_prefix_caching=os.environ.get("PREFIX","0")=="1",max_num_batched_tokens=8192,max_num_seqs=32,seed=0)
    if K in("hb","vllm64"): kw["block_size"]=64
    if K=="hb": kw["compilation_config"]={"cudagraph_mode":"FULL_DECODE_ONLY"}; kw["enable_extensible_kv_cache"]=False
    kw.update(json.loads(os.environ.get("EXTRA","{}"))); t0=time.time(); m=LLM(os.environ.get("PATH_","Qwen/"+NAME),**kw); log(start_seconds=round(time.time()-t0,1),vllm=vllm.__version__,torch=torch.__version__,gpu=sh("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader"),settings={k:str(v) for k,v in kw.items()})
    TP=lambda p:[{"prompt_token_ids":x} for x in p]; med=st.median
    def run(B,L,n,off=0):
        p=TP([wk[i*L+off:i*L+L+off] for i in range(B)]); s=SamplingParams(temperature=0.,max_tokens=n,ignore_eos=True,detokenize=False); t=time.perf_counter(); o=m.generate(p,s,use_tqdm=False); return (time.perf_counter()-t)*1e3,o
    if "bits" in PART:
        def gen(bs):
            tk=np.zeros((N,NT),np.int64); lp=np.zeros((N,NT),np.float64)
            for a in range(0,N,bs):
                for j,o in enumerate(m.generate(TP(pr[a:a+bs]),[SamplingParams(temperature=1.,max_tokens=NT,ignore_eos=True,logprobs=0,seed=100+i,detokenize=False) for i in range(a,min(N,a+bs))],use_tqdm=False)):
                    c=o.outputs[0]; tk[a+j]=c.token_ids; lp[a+j]=[d[t].logprob for d,t in zip(c.logprobs,c.token_ids)]
            return tk,lp
        def score(tk,bs,order):
            lp=np.zeros((N,NT),np.float64)
            for a in range(0,N,bs):
                o=order[a:a+bs]
                for j,r in zip(o,m.generate(TP([pr[j]+tk[j].tolist() for j in o]),SamplingParams(temperature=0.,max_tokens=1,prompt_logprobs=0,detokenize=False),use_tqdm=False)): lp[j]=[r.prompt_logprobs[len(pr[j])+t][int(tk[j,t])].logprob for t in range(NT)]
            return lp
        def cmp_(n,a,b): log(compare=n,tokens=a.size,log_probs_that_differ=int((a!=b).sum()),mean_gap=float(np.abs(a-b).mean()),max_gap=float(np.abs(a-b).max()))
        tk,lp=gen(32); t4,l4=gen(4); order=sorted(range(N),key=lambda j:(j*7)%N); s4=score(tk,4,order); s1=score(tk,1,list(range(N)))
        cmp_("generation (batch 32) against its own scoring pass (batch 4, other order)",lp,s4); cmp_("scoring pass, batch 4 against batch 1",s4,s1); log(compare="generation, batch 32 against batch 4",sequences_that_split=int((tk!=t4).any(1).sum()),of=N); h=lambda x:hashlib.sha256(x.tobytes()).hexdigest()[:16]; log(tokens_sha=h(tk),log_prob_sha=h(lp.astype(np.float32))); np.savez(f"{TOP}/out/in_{K}_{TG}.npz",tok=tk,lp=lp,s4=s4)
    for ck in CK:
        if len(CK)>1 or ck!="default": sh("nvidia-smi "+("-rgc" if ck=="default" else "-lgc 900,900")); time.sleep(1)
        mhz=lambda: sh("nvidia-smi --query-gpu=clocks.sm --format=csv,noheader")
        if "speed" in PART:
            run(4,1024,8); run(32,512,8)
            for B,L in((1,1024),(1,2048),(4,1024),(1,4096)): v=[run(B,L,1)[0] for _ in range(11)][1:]; log(speed="prompt",clock=ck,size=[B,L],ms=round(med(v),2),lo=round(min(v),2),hi=round(max(v),2),mhz=mhz())
            for B in(1,8,32):
                v=[]
                for _ in range(3): a=med([run(B,512,1)[0] for _ in range(3)]); v.append((run(B,512,129)[0]-a)/128)
                log(speed="next token",clock=ck,batch=B,prompt=512,ms=round(med(v),3),lo=round(min(v),3),hi=round(max(v),3))
        if "e2e" in PART:
            run(1,1024,64)
            for B,L in((1,512),(1,1024),(1,2048),(1,4096),(4,4096)):
                v,sh_=[],set()
                for _ in range(6): t,o=run(B,L,256); v.append(t); sh_.add(hashlib.sha256(torch.tensor([list(x.outputs[0].token_ids) for x in o]).numpy().tobytes()).hexdigest()[:16])
                v=v[1:]; log(e2e="prompt and 256 tokens",clock=ck,size=[B,L],ms=round(med(v),1),lo=round(min(v),1),hi=round(max(v),1),tokens_sha=sorted(sh_),mhz=mhz())
        if "long" in PART:
            for B,L in((1,8192),(1,16384),(4,8192)):
                run(B,L,1); v=[run(B,L,1)[0] for _ in range(5)]; w=[run(B,L,129)[0] for _ in range(3)]; log(long="prompt",clock=ck,size=[B,L],ms=round(med(v),1),lo=round(min(v),1),hi=round(max(v),1),next_token_ms=round((med(w)-med(v))/128,3),mhz=mhz())
        if "serve" in PART:      # continuous batching: 128 requests of mixed length, 32 at a time, as a server sees them
            r=np.random.default_rng(0); Ls=r.integers(64,2048,128); Ns=r.integers(32,256,128); of=r.integers(0,30000,128); p=TP([wk[o:o+l] for o,l in zip(of,Ls)]); s=[SamplingParams(temperature=0.,max_tokens=int(n),ignore_eos=True,detokenize=False) for n in Ns]; v,sh_=[],set()
            for _ in range(4): t=time.perf_counter(); o=m.generate(p,s,use_tqdm=False); v.append(time.perf_counter()-t); sh_.add(hashlib.sha256(b"".join(np.array(x.outputs[0].token_ids,np.int64).tobytes() for x in o)).hexdigest()[:16])
            v=v[1:]; log(serve="128 mixed requests, 32 at a time",clock=ck,seconds=round(med(v),3),lo=round(min(v),3),hi=round(max(v),3),new_tokens=int(Ns.sum()),prompt_tokens=int(Ls.sum()),output_tokens_per_second=round(int(Ns.sum())/med(v),1),tokens_sha=sorted(sh_))
    if CK!=["default"]: sh("nvidia-smi -rgc")
    log(done=True)

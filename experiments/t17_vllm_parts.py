# GPU time per kernel of one vLLM decoding step (batch 32, 512-token prompts, 900 MHz), from its own profiler
import os,json,glob,gzip,subprocess,time,shutil
NAME=os.environ["MODEL"]; BI=os.environ.get("VLLM_BATCH_INVARIANT","0")=="1"; K="vllm_bi" if BI else "vllm"; TG=NAME.split("-")[-1]
def log(**k): print("OP "+json.dumps(k),flush=True)
if __name__=="__main__":
    from vllm import LLM,SamplingParams; from vllm.config import ProfilerConfig
    d=f"/tmp/prof_{K}_{TG}"; shutil.rmtree(d,ignore_errors=True); J=json.load(open(f"out/prompts_{TG}.json")); wk=J["wiki"]
    m=LLM("Qwen/"+NAME,dtype="bfloat16",max_model_len=4352,gpu_memory_utilization=.85,enable_prefix_caching=False,max_num_batched_tokens=8192,max_num_seqs=32,seed=0,profiler_config=ProfilerConfig(profiler="torch",torch_profiler_dir=d))
    CK=os.environ.get("CLOCK","lock900"); subprocess.run("nvidia-smi "+("-lgc 900,900" if CK=="lock900" else "-rgc"),shell=True,capture_output=True); time.sleep(1); N1,N2=2,18; res=[]
    for B,L in((1,1024),(1,2048),(4,1024),(1,4096)) if os.environ.get("PROMPTS")=="1" else():      # GPU time of reading a prompt
        p=[{"prompt_token_ids":wk[i*L:i*L+L]} for i in range(B)]; S1=SamplingParams(temperature=0.,max_tokens=1,ignore_eos=True,detokenize=False); m.generate(p,S1,use_tqdm=False); shutil.rmtree(d,ignore_errors=True); m.start_profile(); m.generate(p,S1,use_tqdm=False); m.stop_profile(); time.sleep(8); t=0.
        for f in glob.glob(d+"/**/*.json*",recursive=True): t+=sum(x["dur"] for x in json.load(gzip.open(f) if f.endswith("gz") else open(f)).get("traceEvents",[]) if x.get("cat")=="kernel")
        log(prompt_gpu_ms=round(t/1e3,2),system=K,model=NAME,clock=CK,size=[B,L])
    for B in(1,32):
        p=[{"prompt_token_ids":wk[i*512:i*512+512]} for i in range(B)]; S=lambda n:SamplingParams(temperature=0.,max_tokens=n,ignore_eos=True,detokenize=False); m.generate(p,S(8),use_tqdm=False); out=[]
        for n in(N1,N2):      # the difference of two runs is N2 - N1 decoding steps
            shutil.rmtree(d,ignore_errors=True); m.start_profile(); m.generate(p,S(n),use_tqdm=False); m.stop_profile(); time.sleep(12); G={}
            for f in glob.glob(d+"/**/*.json*",recursive=True):
                for x in json.load(gzip.open(f) if f.endswith("gz") else open(f)).get("traceEvents",[]):
                    if x.get("cat")=="kernel": c=G.setdefault(x["name"],[0,0.]); c[0]+=1; c[1]+=x["dur"]
            out.append(G)
        a,b=out; r={k:((b[k][0]-a.get(k,[0,0])[0])/(N2-N1),(b[k][1]-a.get(k,[0,0])[1])/(N2-N1)/1e3) for k in b}; log(parts=K,model=NAME,clock=CK,batch=B,kernels_per_step=round(sum(c for c,_ in r.values())),gpu_ms_per_step=round(sum(t for _,t in r.values()),3),largest={k[:95]:[round(c,1),round(t,3)] for k,(c,t) in sorted(r.items(),key=lambda z:-z[1][1])[:14]})
    subprocess.run("nvidia-smi -rgc",shell=True,capture_output=True); log(done=True)

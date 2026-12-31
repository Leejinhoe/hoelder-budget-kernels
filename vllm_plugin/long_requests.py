# HB and default vLLM under the conditions of two papers.  SYS_: hb | vllm
#   SamePath (2612.11575): 16 prompts (GSM8K, HumanEval) x 4 seeds, temperature 1, 512 new tokens, 64 / 8 requests at a time; output tokens per second
#   Canonifier (2612.08359): prompts of 8,192 tokens, one request (and eight) at a time; time to the first token and time per decoded token
import os,json,time,subprocess,statistics as st,hashlib
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); TOP=os.path.dirname(HERE); NAME=os.environ["MODEL"]; TG=NAME.split("-")[-1]; K=os.environ["SYS_"]; RD=os.environ.get("ROUND","0")
if K=="hb": os.environ["HB"]="1"; os.environ["HB_D"]=f"{TOP}/constants/D_{TG}.npz"; os.environ["HB_DIR"]=HERE
def log(**k): print("OP "+json.dumps(dict(k,system=K,model=NAME,round=RD)),flush=True)
def sh(c): return subprocess.run(c,shell=True,capture_output=True,text=True).stdout.strip()
if __name__=="__main__":
    from vllm import LLM,SamplingParams; import vllm,torch
    from transformers import AutoTokenizer; from datasets import load_dataset
    tok=AutoTokenizer.from_pretrained("Qwen/"+NAME); chat=lambda s: tok(tok.apply_chat_template([{"role":"user","content":s}],tokenize=False,add_generation_prompt=True)).input_ids
    q=[chat(e["question"]) for e in load_dataset("openai/gsm8k","main",split="test").select(range(8))]+[chat("Complete this Python function.\n\n"+e["prompt"]) for e in load_dataset("openai/openai_humaneval",split="test").select(range(8))]
    wk=tok("\n\n".join(load_dataset("Salesforce/wikitext","wikitext-2-raw-v1",split="test")["text"])).input_ids
    kw=dict(dtype="bfloat16",max_model_len=8512,gpu_memory_utilization=.85,enable_prefix_caching=False,max_num_batched_tokens=8192,max_num_seqs=64,seed=0)
    if K=="hb": kw.update(block_size=64,compilation_config={"cudagraph_mode":"FULL_DECODE_ONLY"},enable_extensible_kv_cache=False)
    m=LLM("Qwen/"+NAME,**kw); log(vllm=vllm.__version__,torch=torch.__version__,gpu=sh("nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv,noheader"),tune=os.environ.get("HB_TUNE",""),prompt_tokens=[len(x) for x in q],settings={k:str(v) for k,v in kw.items()})
    TP=lambda p:[{"prompt_token_ids":x} for x in p]; med=st.median; mhz=lambda: sh("nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv,noheader")
    def go(p,s): t=time.perf_counter(); o=m.generate(TP(p),s,use_tqdm=False); return time.perf_counter()-t,o
    S=lambda seed,n=512: SamplingParams(temperature=1.,seed=seed,max_tokens=n,ignore_eos=True,detokenize=False)
    H=lambda oo: hashlib.sha256(np.array([list(o.outputs[0].token_ids) for o in oo],np.int64).tobytes()).hexdigest()[:16]
    R=[(p,S(1000*k+i)) for k in range(4) for i,p in enumerate(q)]; go([r[0] for r in R],[S(1,16)]*64)
    v,h=[],set()
    for _ in range(4): t,o=go([r[0] for r in R],[r[1] for r in R]); v.append(64*512/t); h.add(H(o)); f=mhz()
    v=v[1:]; ref=o; log(serve="SamePath conditions",at_a_time=64,tokens_per_second=round(med(v),1),lo=round(min(v),1),hi=round(max(v),1),tokens_sha=sorted(h),mhz=f)
    v,same=[],0
    for a in range(0,64,8): t,o=go([r[0] for r in R[a:a+8]],[r[1] for r in R[a:a+8]]); v.append(8*512/t); same+=sum(list(x.outputs[0].token_ids)==list(y.outputs[0].token_ids) for x,y in zip(o,ref[a:a+8]))
    log(serve="SamePath conditions",at_a_time=8,tokens_per_second=round(med(v),1),lo=round(min(v),1),hi=round(max(v),1),responses_equal_to_64_at_a_time=[same,64])
    v=[512/go([R[0][0]],[R[0][1]])[0] for _ in range(4)][1:]; log(serve="SamePath conditions",at_a_time=1,tokens_per_second=round(med(v),1),lo=round(min(v),1),hi=round(max(v),1))
    G=lambda n: SamplingParams(temperature=0.,max_tokens=n,ignore_eos=True,detokenize=False); P8=lambda B: [wk[i*8192:(i+1)*8192] for i in range(B)]
    v=[go(P8(1),G(1))[0]*1e3 for _ in range(8)][1:]; log(first_token="Canonifier conditions",prompt=8192,batch=1,ms=round(med(v),2),lo=round(min(v),2),hi=round(max(v),2),mhz=mhz())
    for B in(1,8):
        v=[]
        for _ in range(3): a=med([go(P8(B),G(1))[0] for _ in range(3)]); v.append((go(P8(B),G(129))[0]-a)/128*1e3)
        log(next_token="Canonifier conditions",prompt=8192,batch=B,ms=round(med(v),3),lo=round(min(v),3),hi=round(max(v),3))
    log(done=True)

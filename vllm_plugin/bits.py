# TG=8B envs/vl/bin/python vllm_plugin/bits.py   (first: envs/vl/bin/python vllm_plugin/prompts.py Qwen/Qwen3-8B)
# bits only, no timing: HB inside vLLM on this GPU, against the hashes recorded on the H100 on 2026-12-27 (1.7B and 4B: also those of A100, L4)
import os,json,time,subprocess,hashlib
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); TOP=os.path.dirname(HERE); TG=os.environ["TG"]; NAME="Qwen/Qwen3-"+TG; os.environ.update(HB="1",HB_D=f"{TOP}/constants/D_{TG}.npz",HB_DIR=HERE,VLLM_WORKER_MULTIPROC_METHOD="spawn"); T0=time.time()
G17={"greedy 1x512": "660326151367c217", "greedy 1x1024": "30a5b84cb1d4683f", "greedy 1x2048": "8a19a6887c202d64", "greedy 1x4096": "f215ef047209bb51", "greedy 4x4096": "816071015f102ace"}; G4={"greedy 1x512": "2601f8d33834c103", "greedy 1x1024": "7a2c00eeaea2d02e", "greedy 1x2048": "f13894ecd28a6459", "greedy 1x4096": "3ec3bd2996b87326", "greedy 4x4096": "e3cf9dd651b19bd5"}
REF={"8B":{"tokens":"267d04bb5a91ea38","log_probs":"8457a093db4bb7b4","sampled_64x512":"a35a70cc1850b802"},
     "14B":{"tokens":"667c2b3c19f24697","log_probs":"3e2398134f3c037f","sampled_64x512":"5b570f4adc475cf7","greedy 1x512":"44d3f898019eb754","greedy 1x1024":"852d2e4ef996881a","greedy 1x2048":"32a3cdf5867e37d5","greedy 1x4096":"765fd31ba75ef2b6","greedy 4x4096":"c6b2d9a0ba3e240e"},
     "1.7B":{"tokens":"94f8ff35dcdb6d35","log_probs":"70c909eef2b05c30",**G17},"4B":{"tokens":"910a6302bddc4f24","log_probs":"d8768d0ff3ac4a22",**G4}}[TG]
def log(**k): print("OP "+json.dumps(dict(k,model=TG,sec=round(time.time()-T0))),flush=True)
def ck(n,h): n in REF and log(check=n,here=h,h100=REF[n],equal=h==REF[n])
sha=lambda x: hashlib.sha256(x.tobytes()).hexdigest()[:16]
if __name__=="__main__":
    from vllm import LLM,SamplingParams; import vllm,torch
    from transformers import AutoTokenizer; from datasets import load_dataset
    J=json.load(open(f"{TOP}/out/prompts_{TG}.json")); pr,wk=J["prompts"],J["wiki"]; N=len(pr); NT=256
    m=LLM(NAME,dtype="bfloat16",max_model_len=4352,gpu_memory_utilization=float(os.environ.get("MEM",".88")),enable_prefix_caching=False,max_num_batched_tokens=int(os.environ.get("MBT","2048")),max_num_seqs=64,seed=0,block_size=64,compilation_config={"cudagraph_mode":"FULL_DECODE_ONLY"},enable_extensible_kv_cache=False)
    log(vllm=vllm.__version__,torch=torch.__version__,gpu=subprocess.run("nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv,noheader",shell=True,capture_output=True,text=True).stdout.strip())
    TP=lambda p:[{"prompt_token_ids":x} for x in p]; G=lambda p,s: m.generate(TP(p),s,use_tqdm=False)
    def gen(bs):
        tk=np.zeros((N,NT),np.int64); lp=np.zeros((N,NT),np.float64)
        for a in range(0,N,bs):
            for j,o in enumerate(G(pr[a:a+bs],[SamplingParams(temperature=1.,max_tokens=NT,ignore_eos=True,logprobs=0,seed=100+i,detokenize=False) for i in range(a,min(N,a+bs))])): c=o.outputs[0]; tk[a+j]=c.token_ids; lp[a+j]=[d[t].logprob for d,t in zip(c.logprobs,c.token_ids)]
        return tk,lp
    def score(tk,bs,order):
        lp=np.zeros((N,NT),np.float64)
        for a in range(0,N,bs):
            o=order[a:a+bs]
            for j,r in zip(o,G([pr[j]+tk[j].tolist() for j in o],SamplingParams(temperature=0.,max_tokens=1,prompt_logprobs=0,detokenize=False))): lp[j]=[r.prompt_logprobs[len(pr[j])+t][int(tk[j,t])].logprob for t in range(NT)]
        return lp
    tk,lp=gen(32); ck("tokens",sha(tk)); ck("log_probs",sha(lp.astype(np.float32))); np.savez(f"{TOP}/out/bits_{TG}.npz",tok=tk,lp=lp)
    t4,l4=gen(4); s4=score(tk,4,sorted(range(N),key=lambda j:(j*7)%N)); s1=score(tk,1,list(range(N)))
    log(inside="different values",of=lp.size,batch32_vs_batch4_tokens=int((tk!=t4).sum()),batch32_vs_batch4_log_probs=int((lp!=l4).sum()),generation_vs_scoring=int((lp!=s4).sum()),scoring_4_vs_1=int((s4!=s1).sum()))
    for B,L in((1,512),(1,1024),(1,2048),(1,4096),(4,4096)):
        n=f"greedy {B}x{L}"
        if n in REF: o=G([wk[i*L:i*L+L] for i in range(B)],SamplingParams(temperature=0.,max_tokens=256,ignore_eos=True,detokenize=False)); ck(n,hashlib.sha256(torch.tensor([list(x.outputs[0].token_ids) for x in o]).numpy().tobytes()).hexdigest()[:16])
    tok=AutoTokenizer.from_pretrained(NAME); chat=lambda s: tok(tok.apply_chat_template([{"role":"user","content":s}],tokenize=False,add_generation_prompt=True)).input_ids
    q=[chat(e["question"]) for e in load_dataset("openai/gsm8k","main",split="test").select(range(8))]+[chat("Complete this Python function.\n\n"+e["prompt"]) for e in load_dataset("openai/openai_humaneval",split="test").select(range(8))]
    o=G([p for k in range(4) for p in q],[SamplingParams(temperature=1.,seed=1000*k+i,max_tokens=512,ignore_eos=True,detokenize=False) for k in range(4) for i in range(16)]); ck("sampled_64x512",hashlib.sha256(np.array([list(x.outputs[0].token_ids) for x in o],np.int64).tobytes()).hexdigest()[:16])
    log(done=True)

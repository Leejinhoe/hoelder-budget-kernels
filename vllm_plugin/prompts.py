# prompts for measure.py: 24 GSM8K questions and 8 pieces of WikiText-2, and the WikiText-2 tokens for the timings
import json,os,sys,numpy as np
OUT=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"out"); os.makedirs(OUT,exist_ok=True)
from datasets import load_dataset
from transformers import AutoTokenizer
w="\n\n".join(load_dataset("Salesforce/wikitext","wikitext-2-raw-v1",split="test")["text"]); g=list(load_dataset("openai/gsm8k","main",split="test").select(range(24)))
for name in sys.argv[1:]:
    tok=AutoTokenizer.from_pretrained(name); pr=[tok(f"Question: {e['question'].strip()}\nAnswer:").input_ids for e in g]; wk=tok(w).input_ids; G=np.random.default_rng(1); pr+=[wk[i*4000:i*4000+int(G.integers(600,1400))] for i in range(8)]
    json.dump(dict(prompts=pr,wiki=wk[:40000]),open(f"{OUT}/prompts_{name.split('-')[-1]}.json","w")); print(name,len(pr),len(wk))

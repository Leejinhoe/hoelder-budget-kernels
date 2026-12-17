import numpy as np,json
from transformers import AutoTokenizer
from datasets import load_dataset
q=[e["question"].strip() for e in load_dataset("openai/gsm8k","main",split="test").select(range(32))]
for t in("1.7B","4B"):
    k=AutoTokenizer.from_pretrained("Qwen/Qwen3-"+t); R={a:b for a,b in np.load(f"out/gen8_{t}.npz").items()}; print("OP",json.dumps(dict(model=t,shapes={a:list(b.shape) for a,b in R.items()})))
    for a,b in(("v8_b16","v8_b4"),("stock_b16","stock_b4"),("stock_b16","v8_b16"),("hb_b16","v8_b16")):
        x,y=R[a],R[b]; n,l=min(len(x),len(y)),min(x.shape[1],y.shape[1]); d=x[:n,:l]!=y[:n,:l]; f=[int(z.argmax()) for z in d if z.any()]; print("OP",json.dumps(dict(model=t,compare=[a,b],texts=n,tokens=l,split=len(f),first=sorted(f))))
    T=[k.decode(z.tolist()) for z in R["v8_b16"]]; print("OP",json.dumps(dict(model=t,replacement_characters=sum("�" in z for z in T),empty=sum(not z.strip() for z in T),fewer_than_20_distinct_tokens=sum(len(set(z.tolist()))<20 for z in R["v8_b16"]))))
    for i in range(32): print("TX",json.dumps([t,i,q[i],T[i]],ensure_ascii=False))

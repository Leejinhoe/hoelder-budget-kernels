exec(open("experiments/common8.py").read())
from datasets import load_dataset
NAME=os.environ["MODEL"]; TG=NAME.split("-")[-1]; NP,NT=32,128; R={}; 
R={k:v for k,v in np.load(f"out/gen8_{TG}.npz").items() if k.startswith("v8")}; m=W8("Qwen/"+NAME,("stock",)); pr=[m.tok(f"Question: {e['question'].strip()}\nAnswer:").input_ids for e in load_dataset("openai/gsm8k","main",split="test").select(range(NP))]
def gen(bs):                     # greedy, every step recomputes the whole prefix; right padding to a multiple of 128
    out=[]
    for a in range(0,len(pr),bs):
        s=[list(p) for p in pr[a:a+bs]]; n0=[len(p) for p in s]; mx=-(-(max(n0)+NT)//128)*128; t=torch.zeros(len(s),mx,dtype=torch.long,device=dev)
        for j,p in enumerate(s): t[j,:len(p)]=torch.tensor(p,device=dev)
        pos=torch.tensor(n0,device=dev); r=torch.arange(len(s),device=dev)
        for _ in range(NT): l=-(-int(pos.max())//128)*128; h=m.body(t[:,:l],"stock","stock"); y=m.out(h[r*l+pos-1],"stock").argmax(-1); t[r,pos]=y; pos+=1
        out+=[t[j,n0[j]:n0[j]+NT].cpu().numpy() for j in range(len(s))]
    return np.stack(out)
def cmpg(a,b): n=min(len(R[a]),len(R[b])); d=R[a][:n]!=R[b][:n]; f=[int(x.argmax()) for x in d if x.any()]; log(compare=[a,b],model=NAME,texts_that_split=len(f),of=n,first_split_positions=sorted(f))
for bs in(16,4): R[f"stock_b{bs}"]=gen(bs)
cmpg("stock_b16","stock_b4"); cmpg("stock_b16","v8_b16"); np.savez(f"out/gen8s_{TG}.npz",**R)
def loop(x): x=x.tolist(); return any(x[-3*p:-2*p]==x[-2*p:-p]==x[-p:] for p in range(1,13))      # the text ends in a short phrase said three times
log(model=NAME,ends_in_a_loop={k:[i for i,x in enumerate(v) if loop(x)] for k,v in R.items()}); log(text18={k:m.tok.decode(R[k][18].tolist())[:420] for k in("stock_b16","stock_b4","v8_b16")}); log(done=True)

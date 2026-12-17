exec(open("experiments/common.py").read())
from datasets import load_dataset
NAME=os.environ["MODEL"]; TG=NAME.split("-")[-1]; GP=torch.cuda.get_device_name(0).replace("NVIDIA ","").replace("Tesla ","").split("-")[0]; NP,NT=int(os.environ.get("NP","32")),int(os.environ.get("NT","128")); R={}
def gen(m,sy,pr,bs):             # greedy, every step recomputes the whole prefix; right padding to a multiple of 128
    out=[]
    for a in range(0,len(pr),bs):
        s=[list(p) for p in pr[a:a+bs]]; n0=[len(p) for p in s]; mx=-(-(max(n0)+NT)//128)*128; t=torch.zeros(len(s),mx,dtype=torch.long,device=dev)
        for j,p in enumerate(s): t[j,:len(p)]=torch.tensor(p,device=dev)
        pos=torch.tensor(n0,device=dev); r=torch.arange(len(s),device=dev)
        for _ in range(NT):
            l=-(-int(pos.max())//128)*128; h=m.body(t[:,:l],*SYS[sy]); y=m.out(h[r*l+pos-1],SYS[sy][0]).argmax(-1); t[r,pos]=y; pos+=1
        out+=[t[j,n0[j]:n0[j]+NT].cpu().numpy() for j in range(len(s))]
    return np.stack(out)
def cmpg(a,b): d=R[a]!=R[b]; f=[int(x.argmax()) for x in d if x.any()]; log(compare=[a,b],model=NAME,texts_that_split=len(f),of=len(d),first_split_positions=sorted(f))
for sy in("stock","hb"):
    gc.collect(); torch.cuda.empty_cache(); m=LM("Qwen/"+NAME,(sy,)); pr=[m.tok(f"Question: {e['question'].strip()}\nAnswer:").input_ids for e in load_dataset("openai/gsm8k","main",split="test").select(range(NP))]
    for bs in((16,4) if not T4 else (16,)): t0=time.time(); R[f"{sy}_b{bs}"]=gen(m,sy,pr,bs); log(generated=f"{sy}_b{bs}",sha=hashlib.sha256(R[f"{sy}_b{bs}"].tobytes()).hexdigest()[:16],seconds=round(time.time()-t0,1)); np.savez(f"out/gen_{TG}_{GP}.npz",**R)
    for i in(0,1,2): log(text=f"{sy}_b16",question=i,output=m.tok.decode(R[f"{sy}_b16"][i].tolist())[:700])
    if not T4: cmpg(f"{sy}_b16",f"{sy}_b4")
    del m
cmpg("stock_b16","hb_b16"); log(done=True)

# decode speed against a fair stock step (shared heads read the cached K and V in place, no copies), both clocks; and the prompt read in other batch sizes
import os
s=open("experiments/t10_cache.py").read(); s=s[:s.index("hs=lambda x:")]; os.environ["PART"]="model"
def rp1(a,b):
    global s; assert s.count(a)==1,(a,s.count(a)); s=s.replace(a,b)
rp1("for c in range(0,b,4):","for c in range(0,b,PC):"); rp1("e=min(4,b-c)","e=min(PC,b-c)")
rp1("            else: C[i][0][r,pk]","            elif NOCOPY: C[i][0][r,pk]=k.reshape(-1,D); C[i][1][r,pk]=v.reshape(-1,D); y=F.scaled_dot_product_attention(q.reshape(B*KV,1,H//KV,D),C[i][0][:,None,:lu],C[i][1][:,None,:lu],attn_mask=mask.expand(B,KV,1,lu).reshape(B*KV,1,1,lu)).reshape(B,H,D)\n            else: C[i][0][r,pk]")
PC=4; NOCOPY=True; exec(s)
old=np.load(f"out/cache_{TG}_L4.npz"); clock=lambda a: sh("nvidia-smi "+a).strip()[-80:]; R={k:None for k in("stock","hb")}; res={}
for k in("stock","hb"):
    if k=="hb": m.S.pop("stock"); m.head.pop("stock"); gc.collect(); torch.cuda.empty_cache(); m.direct("wb",DS)
    R=Run(k); TK=torch.from_numpy(old[k+"_tok"]).to(dev); LP=torch.from_numpy(old[k+"_lp"]).to(dev)
    for ck_ in("default","lock900"):
        msg=clock("-lgc 900,900" if ck_=="lock900" else "-rgc"); time.sleep(1)
        for bs in(32,4):
            tk,lp,_,ms=generate(R,bs); q=min(len(tk),len(TK)); log(step="one token per sequence",system=k+("_nocopy" if k=="stock" else ""),model=NAME,clock=ck_,batch=bs,ms=round(ms,2),mhz=clk(),tokens_that_differ_from_first_run=int((tk!=TK).sum()),log_probs_that_differ_T1=int((lp[...,0]!=LP[...,0]).sum()))
    clock("-rgc")
    for PC in(1,2):
        tk,lp,_,_=generate(R,32); log(system=k,model=NAME,prompts_read_in_batches_of=PC,tokens_that_differ=int((tk!=TK).sum()),sequences_that_split=int((tk!=TK).any(1).sum()),log_probs_that_differ_T1=int((lp[...,0]!=LP[...,0]).sum()))
    PC=4
log(done=True)

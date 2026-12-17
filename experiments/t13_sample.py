# (1) does torch's GPU random generator give the same numbers on every GPU?  (2) follow the L4 tokens with a cache here: log-probabilities.  (3) sample with CPU random numbers: the same text on every GPU?
import os
os.environ["PART"]="model"; s=open("experiments/t10_cache.py").read(); s=s[:s.index("hs=lambda x:")]; T4_=os.environ.get("SMALL","0")=="1"
for a,b in(("for c in range(0,b,4):","for c in range(0,b,PC):"),("e=min(4,b-c)","e=min(PC,b-c)"),("m=W8(\"Qwen/\"+NAME,(\"stock\",))","m=W8(\"Qwen/\"+NAME,())"),("tok=(lg.float()+noise(t)[a:a+b]).argmax(-1)","tok=FORCE[a:a+b,t] if FORCE is not None else (lg.float()+noise(t)[a:a+b]).argmax(-1)")): assert s.count(a)==1; s=s.replace(a,b)
PC=2 if T4_ else 4; FORCE=None; exec(s); hs=lambda x:hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()[:16]; old=np.load(f"out/cache_{TG}_L4.npz"); GP=torch.cuda.get_device_name(0); BS=8 if T4_ else 32
g=torch.Generator(dev); g.manual_seed(7000); log(gpu=GP,uniform_numbers_of_the_gpu_generator=hs(torch.rand(N,nV,device=dev,generator=g)),first_1000=hs(torch.rand(1000,device=dev,generator=torch.Generator(dev).manual_seed(7000))))
m.direct("wb",DS); R=Run("hb"); tk=torch.from_numpy(old["hb_tok"]).to(dev); a=torch.from_numpy(old["hb_lp"]).to(dev)
FORCE=tk; _,p,_,ms=generate(R,BS); log(test="follow the L4 tokens with a cache here",gpu=GP,model=NAME,batch=BS,log_probs_that_differ=dict(T1=int((a[...,0]!=p[...,0]).sum()),T07=int((a[...,1]!=p[...,1]).sum())),log_prob_sha_here=hs(p))
def noise(t): u=torch.rand(N,nV,generator=torch.Generator().manual_seed(7000+t)).to(dev); n=-torch.log(-torch.log(u.clamp(1e-10,1-1e-7))); NH.update(n.cpu().numpy().tobytes() if t%64==0 else b""); return n
FORCE=None; NH=hashlib.sha256(); t2,p2,_,_=generate(R,BS); b,_=rescore(R,t2,sorted(range(N),key=lambda j:(j*5)%N),2 if T4_ else 4)
log(test="sample with CPU random numbers and a cache",gpu=GP,model=NAME,batch=BS,tokens_sha=hs(t2),log_prob_sha=hs(p2),rescored_here_sha=hs(b),log_probs_that_differ_after_rescoring=int((p2!=b).sum())); np.savez(f"out/sample_{TG}.npz",tok=t2.cpu().numpy(),lp=p2.cpu().numpy()); log(done=True)

exec(open("experiments/common8.py").read())
# v8 on the same windows and questions as p3_accuracy.py; stock and FP32 come window by window / question by question from the earlier L4 run (the L4 stock logits have the same hash in both runs)
import textwrap
NAME=os.environ["MODEL"]; TG=NAME.split("-")[-1]; L=2048; PART=os.environ["PART"]; BK32=[SDPBackend.EFFICIENT_ATTENTION,SDPBackend.MATH]; src=open("experiments/p3_accuracy.py").read(); exec(src[src.index("class Ref:"):src.index('m=LM("Qwen/"+NAME,("stock",))')])
m=W8("Qwen/"+NAME,()); DS=getD(m,TG); ONE={k:torch.ones_like(v) for k,v in DS.items()}; own=hatt
if PART=="kl":
    ids=wiki(m.tok); old=np.load(f"out/kl_{TG}_L4_v7.npz"); NW=len(old["stock"]); X=ids[:NW*L].view(NW,L).to(dev); H32=torch.cat(Ref(m).hidden([X[i:i+4] for i in range(0,NW,4)])).view(NW,L,-1); hw=m.emb.float() if TG=="1.7B" else None
    if hw is None:
        from safetensors import safe_open
        hw=m.emb.float()
        for f in sorted(os.listdir(m.dir)):
            if f.endswith(".safetensors"):
                h=safe_open(os.path.join(m.dir,f),"pt",device="cpu")
                if "lm_head.weight" in h.keys(): hw=h.get_tensor("lm_head.weight").to(BF).to(dev).float()
    a=src.index("    T={}\n    def score"); b=src.index('    score("fp32",None)'); exec(textwrap.dedent(src[a:b])); T.update({k:old[k] for k in("fp32","stock")}); log(windows=NW,earlier={k:round(float(old[k][:,1].mean()),8) for k in old.files})
    for k,d_,att in(("wb",DS,own),("wb_lin",DS,lambda g,*t:flash(*t)),("wide",ONE,own)):
        if TG=="4B" and k=="wb_lin": continue
        if k!="wb_lin": m.S.pop("wb",None); m.head.pop("wb",None); gc.collect(); torch.cuda.empty_cache(); m.direct("wb",d_)
        hatt=att; score(k,lambda x:m(x,"wb","hb")); hatt=own
    np.savez(f"out/kl8_{TG}_L4.npz",**T)
else:
    a=src.index("    from datasets import load_dataset\n    if \"m\" not in"); b=src.index("    if not T4:\n        pk=packs(8)"); PER=25; s=textwrap.dedent(src[a:b]).replace('h=m.body(t,*SYS[sy])','h=m.bodyw(t,"wb")').replace('m.out(h,SYS[sy][0])','m.outw(h)'); exec(s)
    old=np.load(f"out/tasks_{TG}_L4_v7.npz"); assert (old["gold"]==gold).all() and len(old["gold"])==len(Q); ANS.update({k:old[k] for k in("fp32","stock_b16","stock_b4")}); m.direct("wb",DS)
    for k in("fp32","stock_b16","stock_b4"): put(k,ANS[k])
    put("wb_b16",solve("wb",16)); put("wb_b4",solve("wb",4))
    for p in(("stock_b16","stock_b4"),("fp32","stock_b16"),("wb_b16","wb_b4"),("fp32","wb_b16"),("stock_b16","wb_b16")): flips(*p)
    np.savez(f"out/tasks8_{TG}_L4.npz",gold=gold,kind=kind,nc=nc,**ANS)
log(done=True)

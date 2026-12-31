# balancing constants of a new model (same recipe as 1.7B and 4B), its logit hashes, and a KL check against FP32
import os; os.environ["HB_GRIDS"]="hb"; TG=os.environ["TG"]; NAME="Qwen/Qwen3-"+TG
exec(open("experiments/fused.py").read())
from transformers import AutoModelForCausalLM,AutoTokenizer
def free(): gc.collect(); torch.cuda.empty_cache()
tk=wiki(AutoTokenizer.from_pretrained(NAME)); X=tk[:4096].view(4,1024).to(dev); new=not os.path.exists(f"constants/D_{TG}.npz")
if os.environ.get("KL","1")=="1":
    r=AutoModelForCausalLM.from_pretrained(NAME,dtype=torch.float32,device_map="cuda"); R=torch.cat([F.log_softmax(r(X[i:i+1]).logits[0].float(),-1).cpu() for i in range(4)]); del r; free()
    def kl(lg,name):
        v=[]
        for i in range(0,4096,512): p=R[i:i+512].to(dev); q=F.log_softmax(lg[i:i+512].float(),-1); v.append((p.exp()*(p-q)).sum(-1).cpu())
        v=torch.cat(v); log(kl_from_fp32=name,model=TG,mean=float(v.mean()),median=float(v.median()),max=float(v.max()),tokens=len(v))
else: kl=lambda *a: None
if new or os.environ.get("KL","1")=="1":
    m=W8(NAME,("stock",)); DS=getD(m,TG,make=True); lg=m.out(m.body(X,"stock","stock"),"stock"); kl(lg,"BF16"); del lg; m.S.pop("stock"); m.head.pop("stock"); free()
else: m=W8(NAME,()); DS=getD(m,TG)
m.direct("wb",DS); net=Fused(m,DS)
for B,L in((1,128),(1,2048),(4,1024)):
    x,y=net.full(tk[:B*L].view(B,L).to(dev)); lg=net.head(x,y); log(model=TG,gpu=torch.cuda.get_device_name(0),logits=[B,L],sha=sha(lg))
    if (B,L)==(4,1024): kl(lg,"HB")
    del x,y,lg; free()
log(done=True,peak_gb=round(torch.cuda.max_memory_allocated()/2**30,1))

exec(open("experiments/hbtrain.py").read())
tr=text("train"); va=text("validation")[:128*513].view(128,513).to(dev); STEPS=int(os.environ.get("STEPS","200")); SEEDS=int(os.environ.get("SEEDS","5")); LR=2e-5; T0=time.time(); log(train_tokens=len(tr),val=128*512)
m16=load(BF); m32=load(torch.float32); init=[p.detach().clone() for p in m32.parameters()]
@torch.no_grad()
def val(): m32.eval(); r=float(torch.cat([loss(m32,va[i:i+8],True) for i in range(0,128,8)]).double().mean()); m32.train(); return r
def train(k,seed):
    ps=list(m32.parameters()); qs=list(m16.parameters())
    with torch.no_grad():
        for p,i in zip(ps,init): p.copy_(i)
    op=torch.optim.AdamW(ps,lr=LR,weight_decay=.01,foreach=True); G=torch.Generator().manual_seed(seed); order=torch.randperm((len(tr)-1)//513,generator=G)[:STEPS*4]; mode(k); cu=[]
    for s in range(STEPS):
        with torch.no_grad(): torch._foreach_copy_(qs,ps)
        GRID.clear(); X=torch.stack([tr[j*513:j*513+513] for j in order[s*4:s*4+4].tolist()]).to(dev); l=loss(m16,X); l.backward(); cu.append(float(l))
        for p,q in zip(ps,qs): p.grad=q.grad.float(); q.grad=None
        torch.nn.utils.clip_grad_norm_(ps,1.,foreach=True)
        for a in op.param_groups: a["lr"]=LR*min(1,(s+1)/20)
        op.step(); op.zero_grad(set_to_none=True)
        if s+1 in(STEPS//2,): cu_mid=val()
    r=val(); log(train=k,seed=seed,val_mid=cu_mid,val_end=r,loss=[round(x,5) for x in cu],t=round(time.time()-T0)); del op; gc.collect(); torch.cuda.empty_cache(); return r
log(val_start=val())
for sd in range(SEEDS):
    for k in(("bf16","hb","eager") if sd%2==0 else("hb","eager","bf16")): train(k,sd)
log(done="train")

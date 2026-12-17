exec(open("experiments/common8.py").read())
NAME=os.environ["MODEL"]; TG=NAME.split("-")[-1]; L=1024; SYS["wb"]=("wb","hb")
m=W8("Qwen/"+NAME,()); ids=wiki(m.tok); DS=getD(m,TG); m.direct("wb",DS); V=m.emb.shape[0]; X=ids[:33*L].to(dev); seq=lambda i,l=L:X[i*L:i*L+l]
SP={}; xs=ids[:2048].to(dev)
for l in(1024,2048): SP[l]={"wb":bench({"wb":lambda:m(xs[None,:l],"wb","hb")},rep=3,sec=1.)["wb"]["ms"]}
log(speed_v8_ms={l:v["wb"] for l,v in SP.items()},model=NAME)
keep={}; hs=[]
for b in range(0,32,4):
    for a in(b,b+2):             # batches of 2 hold the logits of 4B; a batch of 4 is tested below
        o=m(torch.stack([seq(a),seq(a+1)]),"wb","hb").view(2,L,V)
        for j in(0,1):
            hs.append(sha(o[j]))
            if a+j<8: keep[a+j]=o[j].cpu()
log(sys="wb",model=NAME,gpu="T4",all_sha=hashlib.sha256("".join(hs).encode()).hexdigest()[:16],first=hs[:3])
def cmp(nm,groups):
    d=n=0
    for ix,l in groups:
        o=m(torch.stack([seq(i,l) for i in ix]),"wb","hb").view(len(ix),l,V)
        for j,i in enumerate(ix): z=o[j][:L]; k=keep[i][:len(z)].to(dev); d+=ne(k,z); n+=z.numel()
    log(sys="wb",change=nm,logits_that_differ=d,of=n)
cmp("repeat",[([2*i,2*i+1],L) for i in range(4)]); cmp("order in the batch",[([2*i+1,2*i],L) for i in range(4)]); cmp("batch 1",[([i],L) for i in range(8)]); cmp("batch 4",[([0,1,2,3],L),([4,5,6,7],L)]); cmp("length 512",[([0,1,2,3],512),([4,5,6,7],512)]); cmp("length 2048",[([i],2*L) for i in range(8)])
del m,keep,o; gc.collect(); torch.cuda.empty_cache(); m=W8("Qwen/"+NAME,("stock",))
for l in(1024,2048): SP[l]["stock"]=bench({"s":lambda:m(xs[None,:l],"stock","stock")},rep=3,sec=1.)["s"]["ms"]
log(speed_ms=SP,model=NAME,v8_over_stock={l:round(v["wb"]/v["stock"],4) for l,v in SP.items()}); log(done=True)

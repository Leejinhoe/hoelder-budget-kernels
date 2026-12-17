exec(open("experiments/common.py").read())
NAME=os.environ["MODEL"]; TG=NAME.split("-")[-1]; GP=torch.cuda.get_device_name(0).replace("NVIDIA ","").replace("Tesla ","").split("-")[0]; NS=32; L=1024; SV={}
for sy in("hb","stock"):
    gc.collect(); torch.cuda.empty_cache(); m=LM("Qwen/"+NAME,(sy,)); W_=wiki(m.tok); X=W_[:(NS+1)*L].to(dev); seq=lambda i,l=L:X[i*L:i*L+l]; run=lambda t:m(t,*SYS[sy]); V=m.emb.shape[0]
    log(sys=sy,model=NAME,ids=sha(W_),rope=[sha(t) for t in m.cs(1024)],weights=sha(m.S[sy][0]["q"][0] if sy!="stock" else m.S[sy][0]["q"]))
    tl,top,tv,shs=[],[],[],[]; keep={}; t0=time.time()
    for b in range(0,NS,4):
        o=run(torch.stack([seq(i) for i in range(b,b+4)])).view(4,L,V)
        for j in range(4):
            z=o[j]; i=b+j; y=torch.cat([X[i*L+1:i*L+L+1]]); t=z.argmax(-1); lp=torch.cat([z[a:a+128].double().gather(1,y[a:a+128,None])[:,0]-torch.logsumexp(z[a:a+128].double(),-1) for a in range(0,L,128)]); tl.append(lp.cpu().numpy()); top.append(t.int().cpu().numpy()); tv.append(z.gather(1,y[:,None]).view(torch.int16)[:,0].cpu().numpy()); shs.append(sha(z))
            if i<8: keep[i]=z.cpu()
        del o,z
    SV.update({f"{sy}_logprob":np.stack(tl),f"{sy}_top1":np.stack(top),f"{sy}_target_bits":np.stack(tv),f"{sy}_sha":np.array(shs)}); log(sys=sy,all_sha=hashlib.sha256("".join(shs).encode()).hexdigest()[:16],first=shs[:4],seconds=round(time.time()-t0,1))
    def cmp(nm,it):                                       # it yields (sequence number, rows of logits)
        d=n=f=r=0; mx=0.; ml=0.
        for i,z in it:
            k=keep[i][:len(z)].to(dev); d+=ne(k,z); n+=z.numel(); f+=int((k.argmax(-1)!=z.argmax(-1)).sum()); r+=len(z)
            for a in range(0,len(z),256): mx=max(mx,float((k[a:a+256].float()-z[a:a+256].float()).abs().max())); ml=max(ml,float((torch.log_softmax(k[a:a+256].double(),-1).gather(1,X[i*L+1+a:i*L+1+min(a+256,len(z)),None])-torch.log_softmax(z[a:a+256].double(),-1).gather(1,X[i*L+1+a:i*L+1+min(a+256,len(z)),None])).abs().max()))
            del k
        log(sys=sy,change=nm,logits_that_differ=d,of=n,percent=round(100*d/n,3),top1_changed=f,tokens=r,largest_logit_difference=mx,largest_logprob_difference=ml)
    def batch(ix,l=L):
        o=run(torch.stack([seq(i,l) for i in ix])).view(len(ix),l,V)
        for j,i in enumerate(ix): yield i,o[j][:L]
    def it(g):
        for ix,l in g: yield from batch(ix,l)
    cmp("repeat",it([([0,1,2,3],L),([4,5,6,7],L)])); cmp("order in the batch",it([([3,2,1,0],L),([6,5,4,7],L)])); cmp("batch 1",it([([i],L) for i in range(8)])); cmp("length 512",it([([0,1,2,3],512),([4,5,6,7],512)])); cmp("length 2048",it([([i],2*L) for i in range(8)]))
    if not(T4 and TG=="4B"): cmp("batch 8",it([(list(range(8)),L)]))
    else: cmp("batch 2",it([([2*i,2*i+1],L) for i in range(4)]))
    x=m.emb[X[:L]]; a=F.rms_norm(x,(m.d,),m.N[0]["n1"],1e-6); log(sys=sy,pieces=dict(rms_norm=sha(a),silu=sha(F.silu(a)))); del m,keep
np.savez(f"out/bits_{TG}_{GP}.npz",**SV); log(done=True)

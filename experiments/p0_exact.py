exec(open("experiments/common.py").read())
# 1. the extended linear kernel against exact integer sums in FP64, also with inputs that push the sums to the limit;  2. which tile is faster;  3. the baselines stay inside 2^24
UO=lambda d:(lambda g:20 if g<=8 else 21 if g<=16 else 22 if g<=32 else 23 if g<=63 else 24)(d//128)
def ref(a,b):
    x,w=a[0].view(torch.float16).double(),b[0].view(torch.float16).double(); t=torch.zeros(len(x),len(w),dtype=torch.float64,device=dev); mx=0.; res=torch.zeros_like(t); U=UO(x.shape[1])
    for g in range(0,x.shape[1],128):
        p=x[:,g:g+128].abs()@w[:,g:g+128].abs().T; mx=max(mx,float((res.abs()+p).max())); c=res+x[:,g:g+128]@w[:,g:g+128].T; t+=x[:,g:g+128]@w[:,g:g+128].T; res=c-torch.round(c/2**U)*2**U      # worst partial sum in any order
    k=a[1][:,None]*b[1][None,:]; return (t.float()*k).to(BF),mx
for geo in GEO:
    for d in(1024,2048,2560,3072,4096,6144,9728):
        n,m=256,256; x0,w0=rn(n,d),rn(m,d); same=x0[:1].expand(n,d).contiguous(); hv=(torch.randn(n,d,device=dev).exp()*torch.randn(n,d,device=dev).sign()*3).to(BF); one=torch.ones(n,d,dtype=BF,device=dev); bad={}; peak=0
        for nm,(x,w) in dict(random=(x0,w0),aligned=(same,same),opposite=(same,(-same).contiguous()),heavy=(hv,hv.flip(0).contiguous()),ones=(one,one)).items():
            a,b=prepx(geo,x),prepx(geo,w); r,mx=ref(a,b); peak=max(peak,mx); bad[nm]=ne(hlin(a,b),r)
            if not T4:
                for big in(0,1): y=torch.empty(n,m,dtype=BF,device=dev); ck(LN.hb_lin(P(a[0]),P(a[1]),P(b[0]),P(b[1]),P(y),n,m,d,big)); bad[nm]+=ne(y,r)
            bad[nm]+=ne(hlin(a,b),r); y=torch.empty(n,m,dtype=BF,device=dev); ck(ML[geo].hb_linear(P(a[0]),P(a[1]),P(b[0]),P(b[1]),P(y),n,m,d)); bad[nm]+=ne(y,r)
        log(geo=geo,d=d,wrong=bad,largest_possible_partial_sum=peak,limit=2**24)
if not T4:
    for lock in("nvidia-smi -lgc 900,900","nvidia-smi -rgc"):
        sh(lock); time.sleep(1)
        for n in(1024,2048,4096):
            for m,d in((3072,1024),(1024,3072),(6144,2048),(2048,6144),(9728,2560),(2560,9728),(4096,2560),(1024,2560),(151936,2560)):
                if n==4096 and m>100000: continue
                x,w=rn(n,d),rn(m,d); a,b=prepx("hb",x),prepx("hb",w); y=torch.empty(n,m,dtype=BF,device=dev); f=lambda g:ck(LN.hb_lin(P(a[0]),P(a[1]),P(b[0]),P(b[1]),P(y),n,m,d,g)); r=bench({"cublas":lambda:F.linear(x,w),"t64x128":lambda:f(0),"t128x256":lambda:f(1)},rep=2,sec=.4); log(tile=[n,m,d],lock="900" in lock,ms={k:v["ms"] for k,v in r.items()}); del x,w,a,b,y
log(done=True)

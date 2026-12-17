# attention kernel variants: bits against the released kernel and time per layer (4B sizes)
exec(open("experiments/common.py").read())
VV=json.loads(os.environ["VAR"]); SRC=os.environ.get("SRC","kernels/hb_attention_fast.cu"); LB={}
for k,(c,rc,e) in zip(VV,ThreadPoolExecutor(6).map(cc,[f"{f} -o ab_{k}.so {SRC}" for k,f in VV.items()])):
    if rc: log(error=k,text=e)
    else: LB[k]=ctypes.CDLL(f"./ab_{k}.so")
LB={"base":ML["hb"],**LB}
def run(l,q,k,va,B,H,KV,L,bf): ck(l.hb_attention(P(q),P(k),P(va),P(bf[0]),P(bf[1]),P(bf[2]),P(bf[3]),B*H,B*KV,L)); return bf[0]
for H,KV in((32,8),(16,8)):
    for B,L in((1,1024),(1,2048),(4,1024),(1,4096),(1,8192)):
        torch.manual_seed(L+B+H); q,k,v=rn(B*H*L,D),rn(B*KV*L,D),rn(B*KV*L,D); q[::7]*=6; k[::5]*=3; v[::11]*=20; bf=[torch.empty_like(q),torch.empty_like(k),torch.empty_like(v),torch.empty(B*KV*(L+64),4,device=dev)]
        ref=run(LB["base"],q,k,v,B,H,KV,L,bf).clone(); bad={n:ne(ref,run(l,q,k,v,B,H,KV,L,bf)) for n,l in LB.items()}; r={n:[] for n in LB}; r["flash"]=[]; r["flash_nocopy"]=[]
        N=max(8,int(40/(L/1024)))
        for _ in range(5):
            for n in r:
                f=(lambda:flash(q,k,v,B,H,KV,L)) if n=="flash" else (lambda:flash_nocopy(q,k,v,B,H,KV,L)) if n=="flash_nocopy" else (lambda l=LB[n]:run(l,q,k,v,B,H,KV,L,bf))
                f(); torch.cuda.synchronize(); t=time.perf_counter(); [f() for _ in range(N)]; torch.cuda.synchronize(); r[n].append((time.perf_counter()-t)/N*1e3)
        log(H=H,size=[B,L],values=ref.numel(),bad={k:b for k,b in bad.items() if b} or 0,ms={n:round(sorted(x)[2],4) for n,x in r.items()}); del q,k,v,bf,ref
log(done=True)

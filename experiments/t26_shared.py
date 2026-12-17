# the shared-head decode kernel against dec: bits and time
exec(open("experiments/fused.py").read()); bad={}; tot=0
for H,KV in((16,8),(32,8),(8,8)):
    for Lm,ps in((768,(0,1,63,64,65,511,512,513,640,767)),(4096,(4095,2047,3000))):
        for p0 in ps:
            B=3; torch.manual_seed(Lm+p0); k,v=rn(B*KV*Lm,D),rn(B*KV*Lm,D); k[::3]*=4; v[::5]*=30; q=rn(B*H,D); q[::2]*=8; KO,VO=torch.empty_like(k),torch.empty_like(v); ST=torch.empty(B*KV*Lm,4,device=dev); ck(FU.hb_prep_kv(P(k),P(v),P(KO),P(VO),P(ST),B*KV,Lm)); p=torch.tensor([p0,p0//2,max(0,p0-5)],dtype=torch.int32,device=dev); a,b=torch.empty_like(q),torch.empty_like(q); ck(FU.hb_decode(P(q),P(KO),P(VO),P(ST),P(a),P(p),B,H,KV,Lm))
            for nw in((4,8) if T4 else (4,8,104,108)): ck(FU.hb_decode_shared(P(q),P(KO),P(VO),P(ST),P(b),P(p),B,H,KV,Lm,nw)); bad[nw]=bad.get(nw,0)+ne(a,b); tot+=a.numel()
log(test="shared-head decode kernel against the one-head kernel",values=tot,bits_that_differ=bad)
sh("nvidia-smi "+os.environ.get("CK","-rgc")); time.sleep(1)
for H,KV in((16,8),(32,8)):
    for B in(1,8,32):
        for p0 in(512,600):
            Lm=768; CS=[[torch.zeros(B*KV*Lm,D,dtype=BF,device=dev),torch.zeros(B*KV*Lm,D,dtype=BF,device=dev),torch.ones(B*KV*Lm,4,device=dev)] for _ in range(12)]; q=rn(B*H,D); o=torch.empty_like(q); p=torch.full((B,),p0,dtype=torch.int32,device=dev); r={}
            for nm_,f in(("one head",lambda c:FU.hb_decode(P(q),*[P(t) for t in c],P(o),P(p),B,H,KV,Lm)),("shared, 4 warps",lambda c:FU.hb_decode_shared(P(q),*[P(t) for t in c],P(o),P(p),B,H,KV,Lm,4)),("shared, 8 warps",lambda c:FU.hb_decode_shared(P(q),*[P(t) for t in c],P(o),P(p),B,H,KV,Lm,8)))+(() if T4 else (("tensor cores, 4 warps",lambda c:FU.hb_decode_shared(P(q),*[P(t) for t in c],P(o),P(p),B,H,KV,Lm,104)),("tensor cores, 8 warps",lambda c:FU.hb_decode_shared(P(q),*[P(t) for t in c],P(o),P(p),B,H,KV,Lm,108)))):
                [f(c) for c in CS]; torch.cuda.synchronize(); t=time.perf_counter(); [f(c) for _ in range(15) for c in CS]; torch.cuda.synchronize(); r[nm_]=round((time.perf_counter()-t)/180*1e3,4)
            log(H=H,KV=KV,batch=B,position=p0,ms=r); del CS
sh("nvidia-smi -rgc"); log(done=True)

# decoding attention with the tiles of a head spread over several blocks: bits against the one-head kernel, and time per layer at several cache lengths
exec(open("experiments/fused.py").read()); bad={}; tot=0; CF=[(nw,ks) for nw in(0,104,108) for ks in(1,2,4,8,16)]
call=lambda q,c,o,p,B,H,KV,Lm,nw,ks: ck(FU.hb_decode_split(P(q),*c,P(o),P(p),B,H,KV,Lm,nw,ks) if ks>1 else FU.hb_decode_shared(P(q),*c,P(o),P(p),B,H,KV,Lm,nw) if nw else FU.hb_decode(P(q),*c,P(o),P(p),B,H,KV,Lm))
for H,KV in((16,8),(32,8),(8,8)):
    for Lm,ps in((768,(0,1,63,64,65,511,512,513,640,767)),(4352,(4095,4351,2047,3000)),(8192,(8191,5000))):
        for p0 in ps:
            B=3; torch.manual_seed(Lm+p0); k,v=rn(B*KV*Lm,D),rn(B*KV*Lm,D); k[::3]*=4; v[::5]*=30; q=rn(B*H,D); q[::2]*=8; KO,VO=torch.empty_like(k),torch.empty_like(v); ST=torch.empty(B*KV*Lm,4,device=dev); ck(FU.hb_prep_kv(P(k),P(v),P(KO),P(VO),P(ST),B*KV,Lm)); c=[P(KO),P(VO),P(ST)]; p=torch.tensor([p0,p0//2,max(0,p0-5)],dtype=torch.int32,device=dev); a=torch.empty_like(q); call(q,c,a,p,B,H,KV,Lm,0,1)
            for nw,ks in CF:
                for _ in range(3): b=torch.zeros_like(q); call(q,c,b,p,B,H,KV,Lm,nw,ks); bad[f"{nw}/{ks}"]=bad.get(f"{nw}/{ks}",0)+ne(a,b)
            tot+=3*a.numel()
log(test="split decoding kernels against the one-head kernel",values=tot,bits_that_differ=bad)
for H,KV in((16,8),(32,8)):
    for B in(1,4,8,32):
        for p0,Lm in((600,768),(1100,1280),(2100,2304),(4200,4352)):
            n=6; CS=[[torch.zeros(B*KV*Lm,D,dtype=BF,device=dev),torch.zeros(B*KV*Lm,D,dtype=BF,device=dev),torch.ones(B*KV*Lm,4,device=dev)] for _ in range(n)]; q=rn(B*H,D); o=torch.empty_like(q); p=torch.full((B,),p0,dtype=torch.int32,device=dev); r={}
            for nw,ks in CF:
                f=lambda: [call(q,[P(t) for t in c],o,p,B,H,KV,Lm,nw,ks) for c in CS]
                f(); torch.cuda.synchronize(); t=time.perf_counter(); [f() for _ in range(15)]; torch.cuda.synchronize(); r[f"{nw}/{ks}"]=round((time.perf_counter()-t)/(15*n)*1e6,1)
            b=min(r,key=r.get); log(H=H,batch=B,position=p0,best=b,us=r); del CS
log(done=True)

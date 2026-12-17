exec(open("experiments/common8.py").read())
# which tile shape per layer shape, at a locked clock (the default clock of an L4 is set by its power limit)
for tag,cmd in(("lock900","nvidia-smi -lgc 900,900"),("default","nvidia-smi -rgc")):
    sh(cmd); time.sleep(1)
    for n in(1024,2048,4096):
        for m_,d_ in((4096,2560),(1024,2560),(2560,4096),(9728,2560),(2560,9728),(2048,2048),(1024,2048),(6144,2048),(2048,6144)):
            x,w=rn(n,d_),rn(m_,d_); a,b=prepw(x),prepw(w); f={"cublas":lambda:F.linear(x,w),**{t:(lambda t=t:wlin(a,b,t)) for t in(0,1,2)}}; r={k:min(en(g,.12,.12)[0] for _ in range(2)) for k,g in f.items()}; log(clock=tag,shape=[n,m_,d_],million=round(n*m_/1e6,2),ratio={k:round(v/r["cublas"],3) for k,v in r.items()},best=min((0,1,2),key=lambda t:r[t]),chosen=pick(n,m_,d_),now_over_best=round(r[pick(n,m_,d_)]/min(r[t] for t in(0,1,2)),3))
sh("nvidia-smi -rgc"); log(done=True)

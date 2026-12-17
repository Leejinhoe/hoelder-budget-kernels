# all linear layers and the output layer of the real model, in order (so the weights come from memory, not from the cache), with the rows of a decoding step, by tile
exec(open("experiments/common8.py").read())
for NAME in("Qwen3-1.7B","Qwen3-4B"):
    TG=NAME.split("-")[-1]; m=W8("Qwen/"+NAME,()); DS=getD(m,TG); m.direct("wb",DS); W=[(i,a,m.S["wb"][i][a]) for i in range(m.NL) for _,a in enumerate("qkvogud")]+[(-1,"h",m.head["wb"])]; gb=sum(w[0].numel()*2 for _,_,w in W)/1e9
    for n in(1,32,64):
        X={w[0].shape[1]:prepw(rn(n,w[0].shape[1])) for _,_,w in W}; ref=[sha(wlin(X[w[0].shape[1]],w,0)) for _,_,w in W[:8]+W[-1:]]
        for ck_ in("lock900","default"):
            sh("nvidia-smi "+("-lgc 900,900" if ck_=="lock900" else "-rgc")); time.sleep(.5); r={}
            for ti in(0,4,5,6,7,8,9):
                if ck_=="lock900": assert [sha(wlin(X[w[0].shape[1]],w,ti)) for _,_,w in W[:8]+W[-1:]]==ref,ti
                v=[]
                for _ in range(7):
                    torch.cuda.synchronize(); t=time.perf_counter()
                    for _,_,w in W: wlin(X[w[0].shape[1]],w,ti)
                    torch.cuda.synchronize(); v.append((time.perf_counter()-t)*1e3)
                r[ti]=round(float(np.median(v)),2)
            log(model=TG,clock=ck_,rows=n,weights_gb=round(gb,2),ms_all_linear_by_tile=r,bits="all tiles equal")
    sh("nvidia-smi -rgc"); del m,W; gc.collect(); torch.cuda.empty_cache()
log(done=True)

exec(open("experiments/common8.py").read())
sh("nvidia-smi -rgc")
for n,d in((2048,2560),(2048,4096),(2048,9728),(2048,2048),(2048,6144),(4096,9728)):
    x=rn(n,d); Db=torch.exp(torch.randn(d,device=dev)).clamp(1/64,64).to(BF); R={}
    def go(wr): q=torch.empty(n,d,dtype=BF,device=dev); s=torch.empty(n,device=dev); ck(MW.hb_prepg(1,P(x),P(Db),P(q),P(s),n,d,wr)); return q,s
    base=go(1); bad={w:ne(go(w)[0],base[0])+int((go(w)[1]!=base[1]).sum()) for w in(2,3,4,8)}; r=bench({"v7":lambda:prepx("hb",x),"copy":lambda:x.clone(),**{w:(lambda w=w:go(w)) for w in(1,2,4,8)}},rep=2,sec=.2); log(grid=[n,d],bits_that_differ=bad,ms={k:v["ms"] for k,v in r.items()})
log(done=True)

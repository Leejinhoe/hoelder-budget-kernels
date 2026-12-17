# reference for the M1: tokens, RoPE tables and a hash after every layer; also the logits hashes already in the paper
exec(open("experiments/common8.py").read())
NAME="Qwen/Qwen3-1.7B"; m=W8(NAME,()); DS=getD(m,"1.7B"); m.direct("wb",DS); ids=wiki(m.tok)[:4096]; keep=dict(ids=ids.numpy().astype(np.int32)); H,KV=m.H,m.KV
hh=lambda t: hashlib.sha256(t.contiguous().view(torch.int16).cpu().numpy().tobytes()).hexdigest()[:16]
for L in(128,2048):
    n=L; B=1; co,si=m.cs(L); x=m.emb[ids[:L].to(dev)]; nm=lambda t,w:F.rms_norm(t,(t.shape[-1],),w,1e-6); rp=lambda t:t*co+torch.cat((-t[...,64:],t[...,:64]),-1)*si; sp=lambda t:t.view(B,L,-1,D).transpose(1,2).contiguous(); per=[]
    log(L=L,cos=hh(co),sin=hh(si),emb=hh(x))
    for i,(N,w) in enumerate(zip(m.N,m.S["wb"])):
        a1=nm(x,N["n1"]); z=prepw(a1,DS[i,"a"]); q,k,v=[sp(wlin(z,w[c])) for c in "qkv"]; q1,k1=rp(nm(q,N["qn"])),rp(nm(k,N["kn"])); y=hatt("hb",q1.reshape(-1,D),k1.reshape(-1,D),v.reshape(-1,D),B,H,KV,L); o=y.view(B,H,L,D).transpose(1,2).reshape(n,-1); x1=x+wlin(prepw(o,DS[i,"o"]),w["o"]); z2=prepw(nm(x1,N["n2"]),DS[i,"m"]); g,u=wlin(z2,w["g"]),wlin(z2,w["u"]); p=F.silu(g)*u
        if i==0: log(L=L,layer0=dict(norm=hh(a1),grid=hh(z[0]),q=hh(q),k=hh(k),v=hh(v),q_rope=hh(q1),k_rope=hh(k1),att=hh(y),x1=hh(x1),gate=hh(g),mlp=hh(p)))
        x=x1+wlin(prepw(p,DS[i,"d"]),w["d"]); per.append(hh(x))
    x=nm(x,m.nf); lg=m.outw(x); log(L=L,layers=per,final_norm=hh(x),logits=hh(lg),n=lg.numel()); keep[f"last_{L}"]=lg[-1].float().cpu().numpy()
np.savez_compressed("out/x2_ref.npz",**keep); log(done=True)

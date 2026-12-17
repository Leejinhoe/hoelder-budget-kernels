# each fused operation against the separate PyTorch operations, on the data of the first layers
exec(open("experiments/fused.py").read())
m=W8("Qwen/Qwen3-1.7B",()); DS=getD(m,"1.7B"); m.direct("wb",DS); Z=Fused(m,DS); H,KV=m.H,m.KV
a=torch.empty(65536,dtype=BF,device=dev); ck(FU.hb_tsilu(P(a))); x=torch.arange(65536,dtype=torch.int32,device=dev).to(torch.int16).view(BF); b=F.silu(x); i=((a.view(torch.int16)!=b.view(torch.int16))&~(torch.isnan(a)&torch.isnan(b))).nonzero()[:,0]
print("OP silu",len(i),[(hex(int(j)),float(x[j]),float(a[j]),float(b[j])) for j in i[:3].tolist()+i[-3:].tolist()])
B,L=2,256; ids=wiki(m.tok)[:B*L].to(dev).view(B,L); co,si=m.cs(L); x=m.emb[ids.reshape(-1)]; y=rn(*x.shape); N_,w=m.N[0],m.S["wb"][0]; nm=lambda t,w:F.rms_norm(t,(t.shape[-1],),w,1e-6); rp=lambda t:t*co+torch.cat((-t[...,64:],t[...,:64]),-1)*si; sp=lambda t:t.view(B,L,-1,D).transpose(1,2).contiguous()
def c(n,p,q): q=q.reshape(p.shape); print("OP",n,"values",p.numel(),"differ",int((p!=q).sum()),flush=True)
A=DS[0,"a"]; r=prepw(nm(x,N_["n1"]),A); z=Z.ang(x,None,N_["n1"],(0,"a")); c("norm+grid ints",z[0],r[0]); c("norm+grid scale",z[1],r[1])
xs=x+y; x2=x.clone(); r=prepw(nm(xs,N_["n1"]),A); q=Z.ang(x2,y,N_["n1"],(0,"a")); c("add",x2,xs); c("add+norm+grid",q[0],r[0]); c("scale",q[1],r[1])
Y=wlin(z,w["qkv"]); u,k,v=Y.split([H*D,KV*D,KV*D],1); u,k,v=sp(u),sp(k),sp(v); un=nm(u,N_["qn"]); q0,k0=rp(un),rp(nm(k,N_["kn"])); Q=torch.empty(B*H*L,D,dtype=BF,device=dev); KO,VO,K1,V1=[torch.empty(B*KV*L,D,dtype=BF,device=dev) for _ in range(4)]; ST,S1=[torch.empty(B*KV*L,4,device=dev) for _ in range(2)]
ck(FU.hb_qkv(P(Y),P(N_["qn"]),P(N_["kn"]),P(co),P(si),P(Q),P(KO),P(VO),P(ST),B,H,KV,L,L)); c("q",Q,q0); k0,v0=k0.contiguous(),v.contiguous(); ck(FU.hb_prep_kv(P(k0),P(v0),P(K1),P(V1),P(S1),B*KV,L)); c("k ints",KO,K1); c("v ints",VO,V1); c("k v scales",ST,S1)
one=torch.ones(L,D,dtype=BF,device=dev); zero=torch.zeros(L,D,dtype=BF,device=dev); ck(FU.hb_qkv(P(Y),P(N_["qn"]),P(N_["kn"]),P(one),P(zero),P(Q),P(KO),P(VO),P(ST),B,H,KV,L,L)); c("q norm only",Q,un); d=(Q!=un.reshape(Q.shape)).nonzero(); print("OP",[(d_,float(Q[d_[0],d_[1]]),float(un.reshape(Q.shape)[d_[0],d_[1]])) for d_ in d[:4].tolist()])
O=rn(B*H*L,D); r=prepw(O.view(B,H,L,D).transpose(1,2).reshape(B*L,-1),DS[0,"o"]); z=Z.og(0,O,B*L,L); c("o grid",z[0],r[0]); c("o scale",z[1],r[1])
G=rn(B*L,2*6144); r=prepw(F.silu(G[:,:6144])*G[:,6144:],DS[0,"d"]); z=Z.ze(B*L,6144); ck(FU.hb_sgu(P(G),P(DS[0,"d"]),P(z[0]),P(z[1]),B*L,6144,8)); c("silu grid",z[0],r[0]); c("silu scale",z[1],r[1])

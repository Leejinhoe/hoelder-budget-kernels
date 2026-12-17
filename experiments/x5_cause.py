# why the training forward (Transformers model with HB attention and HB linear layers) is not the measured path: its own RMS norm and RoPE table round differently
exec(open("experiments/hbtrain.py").read())
torch.set_grad_enabled(False); m=load(BF); ids=text("train",1_400_000); m8=W8(NAME,()); m8.direct("wb",DS); mode("hb"); X=ids[:1024].view(1,1024).to(dev); b=m8(X,"wb","hb"); f=lambda: m.lm_head(m.model(input_ids=X,use_cache=False).last_hidden_state.reshape(-1,1024)).contiguous()
log(model="as used in training",differ=ne(f(),b),of=b.numel())
for x in m.modules():
    if type(x).__name__=="Qwen3RMSNorm": x.forward=(lambda w: lambda t: F.rms_norm(t,(t.shape[-1],),w,1e-6))(x.weight)
log(model="+ PyTorch rms_norm",differ=ne(f(),b)); co,si=w8.cs(1024); m.model.rotary_emb.forward=lambda x,p: (co[None],si[None]); log(model="+ the same RoPE table",differ=ne(f(),b))

# Qwen3 with HB kernels inside vLLM.  vLLM keeps the scheduler, continuous batching, KV block manager, prefix cache, CUDA graphs and sampler; only the arithmetic of the model is ours.
#   A KV block holds 64 tokens (block_size=64) = one 64-key tile of the specification.  vLLM's own KV memory of a layer holds the integer keys in its first half and the integer values in its second half.
#   Scales (two floats per key) live in a side buffer indexed by the physical slot, so a block that vLLM shares or reuses carries its scales along.
import os,ctypes,subprocess,json,math,functools
import numpy as np, torch
from torch import nn
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.attention import get_attention_context
BF=torch.bfloat16; F32=torch.float32; D=128; HERE=os.environ.get("HB_DIR",os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P=lambda x: ctypes.c_void_p(x.data_ptr()) if torch.is_tensor(x) else x
LIB={}
def ck(r): assert r==0,f"HB kernel error {r}"
def libs():
    if LIB: return LIB
    a,b=torch.cuda.get_device_capability(); LIB["AR"]=os.environ.get("HB_TUNE") or f"{a}{b}"      # which GPU's speed choices to use; never changes a bit
    for k in("lin","mod","pag"): LIB[k]=ctypes.CDLL(os.path.join(HERE,f"{k}_{a}{b}.so"))
    if (a,b)==(9,0) and os.environ.get("HB_SM90","1")!="0":      # Hopper: same bits, faster products and copies
        for k in("lin90","att90"): LIB[k]=ctypes.CDLL(os.path.join(HERE,k+".so"))
        LIB["T90"]=[(tuple(map(int,k.split(","))),sorted((int(n),t) for n,t in v.items())) for k,v in json.load(open(os.path.join(HERE,"pick90.json"))).items()]
    return LIB
def on_stream(): p=ctypes.c_void_p(torch.cuda.current_stream().cuda_stream); [LIB[k].hb_stream(p) for k in("lin","mod","pag","lin90","att90") if k in LIB]
# ---- speed choices only, copied from v8/fused.py and common8.py: none changes a bit
def few(n,m,d):
    if LIB["AR"]!="80" or n>32: return 9
    return 5 if m>6144 else 26 if n<=16 or (m<=2560 and d<=6144) else 24 if m<=2560 else 8
def pick(n,m,d): k=n*m; return (2 if k>10e6 or (d>4096 and k>5e6) else 0 if k<2.2e6 else 1) if LIB["AR"]=="89" else 2 if k>9e6 else 1 if k>4.5e6 or (d>4096 and k>2e6) else 0
@functools.lru_cache(None)
def pick90(n,m,d):      # the tile that was fastest on an H100 for the nearest measured shape and the next larger measured n
    t=min(LIB["T90"],key=lambda e:abs(math.log(e[0][0]/m))+abs(math.log(e[0][1]/d)))[1]; return next((k for a,k in t if a>=n),t[-1][1])
def wr(d,n):
    if "lin90" in LIB and n>128: return 4 if d<=8192 else 16
    return (32 if d<=(20480 if "lin90" in LIB else 12288) and LIB["AR"]=="80" else 16) if n<=128 else 4 if d<=4096 else 8
def spread(B,Lm,sh):
    if LIB["AR"]!="80": return (8,1) if sh>=4 and B>=16 else (0,1)
    if "lin90" in LIB:      # measured on an H100 with the caches swept by a 128 MB read before every call, as the weights do
        if sh==4 and B<4 and 2048<Lm<=4352: return 104,16
        if 8<=B<16 and sh in(4,5): return (108,2) if sh==5 else (104,4)
    if B>=16: return 104,1
    if B>=4: return (104,4) if Lm<=1024 else (108,4) if Lm<=2048 else (108,8)
    return (0,2) if Lm<=1024 else (0,4) if Lm<=2048 else (104,16) if Lm<=3072 else (108,16)
def ze(n,d,dev): return torch.empty(n,d,dtype=BF,device=dev),torch.empty(n,dtype=F32,device=dev)
def lin(z,w):
    n,(m,d)=len(z[1]),w[0].shape; y=torch.empty(n,m,dtype=BF,device=z[0].device)
    if "lin90" in LIB: ck(LIB["lin90"].hb_lin90(P(z[0]),P(z[1]),P(w[0]),P(w[1]),P(y),n,m,d,pick90(n,m,d))); return y
    ck(LIB["lin"].hb_lin(P(z[0]),P(z[1]),P(w[0]),P(w[1]),P(y),n,m,d,few(n,m,d) if n<=64 else pick(n,m,d))); return y
def ang(x,y,g,A): n,d=x.shape; z=ze(n,d,x.device); ck(LIB["pag"].hb_ang(P(x),P(y),P(g),P(A),P(z[0]),P(z[1]),n,d,wr(d,n))); return z
def prepw(x,A,kind): n,d=x.shape; z=ze(n,d,x.device); ck(LIB["mod"].hb_prepw(kind,P(x),P(A),P(z[0]),P(z[1]),n,d)); return z
def token_logprobs(z,ids):      # takes the place of vLLM's compute_token_logprobs, whose additions run in another order on Blackwell
    z=z if z.dtype in(BF,F32) else z.float(); ids=ids.to(torch.int64); y=torch.empty(ids.shape,dtype=F32,device=z.device); l=ctypes.c_long; ck(LIB["pag"].hb_tlp(P(y),P(z),int(z.dtype==BF),l(z.stride(0)),P(ids),l(ids.stride(0)),len(z),ids.shape[1],z.shape[1],ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))); return y
def own_logprobs():      # generated tokens and prompt scoring both go through this one function
    from vllm.v1.worker.gpu.sample import logprob,prompt_logprob
    for m in(logprob,prompt_logprob): assert hasattr(m,"compute_token_logprobs"),"HB: another vLLM version, its log-prob function has moved"; m.compute_token_logprobs=token_logprobs
SITE={"self_attn.q_proj":("q","a"),"self_attn.k_proj":("k","a"),"self_attn.v_proj":("v","a"),"self_attn.o_proj":("o","o"),"mlp.gate_proj":("g","m"),"mlp.up_proj":("u","m"),"mlp.down_proj":("d","d")}
NORM={"input_layernorm":"n1","post_attention_layernorm":"n2","self_attn.q_norm":"qn","self_attn.k_norm":"kn"}
class HBQwen3ForCausalLM(nn.Module):
    def __init__(s,*,vllm_config,prefix=""):
        super().__init__(); libs(); own_logprobs(); c=vllm_config.model_config.hf_config.get_text_config(); s.config=c; cc=vllm_config.cache_config; s.vllm_config=vllm_config
        assert vllm_config.parallel_config.world_size==1 and cc.block_size==64 and vllm_config.model_config.dtype==BF,"HB: one GPU, block_size=64, bfloat16"
        s.H,s.KV,s.NL,s.d=c.num_attention_heads,c.num_key_value_heads,c.num_hidden_layers,c.hidden_size; s.dev=torch.device("cuda",torch.cuda.current_device()); s.Lm=vllm_config.model_config.max_model_len; s.bs=vllm_config.scheduler_config.max_num_seqs
        assert getattr(c,"head_dim",D)==D and not getattr(c,"attention_bias",False) and abs(c.rms_norm_eps-1e-6)<1e-12
        s.pre=[f"{prefix+'.' if prefix else ''}model.layers.{i}.self_attn.attn" for i in range(s.NL)]
        s.attn=nn.ModuleList([Attention(s.H,D,D**-.5,num_kv_heads=s.KV,cache_config=cc,quant_config=None,prefix=p) for p in s.pre])      # vLLM sizes, allocates and manages the KV blocks from these; their forward is never called
        th=(getattr(c,"rope_parameters",None) or {}).get("rope_theta",None) or getattr(c,"rope_theta",1e6); f=1.0/(th**(np.arange(0,128,2)/128)); x=np.arange(s.Lm)[:,None]*f[None]
        s.co,s.si=[torch.cat([t,t],-1).to(BF) for t in(torch.tensor(np.cos(x),dtype=torch.float32).to(s.dev),torch.tensor(np.sin(x),dtype=torch.float32).to(s.dev))]
        z=np.load(os.environ["HB_D"]); s.DS={(int(k.split("_")[0]),k.split("_")[1]):torch.from_numpy(z[k]).to(s.dev).view(BF) for k in z.files}
        s.W=[{} for _ in range(s.NL)]; s.N=[{} for _ in range(s.NL)]; s.ST={}; s.cache={}
    def embed_input_ids(s,ids): return s.emb[ids]
    def load_weights(s,weights):
        on_stream(); hw=None
        for n,t in weights:
            t=t.to(BF).to(s.dev); n=n.removesuffix(".weight")
            if n=="model.embed_tokens": s.emb=t
            elif n=="model.norm": s.nf=t
            elif n=="lm_head": hw=t
            else:
                i,k=n.removeprefix("model.layers.").split(".",1); i=int(i)
                if k in NORM: s.N[i][NORM[k]]=t
                else: a,q=SITE[k]; s.W[i][a]=prepw(t,s.DS[i,q],2)
        s.hw=prepw(hw if hw is not None else s.emb,s.DS[-1,"h"],2)
        for l in s.W:
            for ks in("qkv","gu"): l[ks]=(torch.cat([l[k][0] for k in ks]),torch.cat([l[k][1] for k in ks])); [l.pop(k) for k in ks]
            torch.cuda.empty_cache()      # give the freed pieces back: 14B on a 40 GB GPU
        x=torch.zeros(1,s.d,dtype=BF,device=s.dev); lin((x,torch.ones(1,dtype=F32,device=s.dev)),s.W[0]["qkv"]); ck(LIB["pag"].hbp_reserve(s.bs*s.H,(s.Lm+63)//64+1)); torch.cuda.synchronize(); torch.cuda.empty_cache(); return None
    def kv(s,i,cache):            # the two halves of the layer's KV memory and the scales
        k=(cache.data_ptr(),cache.shape[0])
        if s.cache.get(i,(0,))[0]!=k:
            nb=cache.shape[0]; one=cache.element_size()*cache.shape[1]*cache.shape[2]*cache.shape[3]; assert cache.shape[1:]==(s.KV,64,2*D) and cache.stride(0)*cache.element_size()==one,(cache.shape,cache.stride())
            s.ST[i]=torch.zeros(nb*s.KV*64,4,dtype=F32,device=s.dev); s.cache[i]=(k,ctypes.c_void_p(cache.data_ptr()),ctypes.c_void_p(cache.data_ptr()+nb*one//2),P(s.ST[i]))
        return s.cache[i][1:]
    def forward(s,input_ids,positions,intermediate_tensors=None,inputs_embeds=None,**kw):
        on_stream(); x=inputs_embeds if inputs_embeds is not None else s.emb[input_ids]; y=None; N=x.shape[0]; H,KV,dev,G=s.H,s.KV,s.dev,LIB["pag"]; assert positions.dtype==torch.int64 and positions.dim()==1
        for i in range(s.NL):
            w,n_=s.W[i],s.N[i]; Y=lin(ang(x,y,n_["n1"],s.DS[i,"a"]),w["qkv"]); md,_,cache,slot=get_attention_context(s.pre[i])
            if md is None: O=torch.zeros(N*H,D,dtype=BF,device=dev)      # memory profiling without attention
            else:
                c=s.kv(i,cache); qs,ln,bt=md.query_start_loc,md.seq_lens,md.block_table; n,nb=bt.shape[0],bt.shape[1]
                if not i: assert qs.dtype==ln.dtype==bt.dtype==torch.int32 and slot.dtype==torch.int64 and bt.stride(0)==nb and qs.shape[0]==n+1 and slot.shape[0]>=N,(qs.dtype,ln.dtype,bt.dtype,slot.dtype,bt.stride(),qs.shape,slot.shape,N)
                Q,O=torch.empty(N*H,D,dtype=BF,device=dev),torch.empty(N*H,D,dtype=BF,device=dev); q=int(md.max_query_len)
                ck(G.hbp_qkv(P(Y),P(n_["qn"]),P(n_["kn"]),P(s.co),P(s.si),P(Q),*c,P(positions),P(slot),N,H,KV))
                if q>1: ck((LIB["att90"].hbp_prompt90 if "att90" in LIB else G.hbp_prompt)(P(Q),*c,P(O),P(qs),P(ln),P(bt),n,nb,N,H,KV))
                if q==1 or n>1: nw,ks=spread(n,s.Lm if q==1 else int(md.max_seq_len),H//KV); ck(G.hbp_step(P(Q),*c,P(O),P(qs),P(ln),P(bt),n,nb,H,KV,nw,ks))
            d=H*D; z=ze(N,d,dev); ck(G.hb_og(P(O),P(s.DS[i,"o"]),P(z[0]),P(z[1]),N,d,1,wr(d,N))); y=lin(z,w["o"])
            z=lin(ang(x,y,n_["n2"],s.DS[i,"m"]),w["gu"]); d=z.shape[1]//2; q_=ze(N,d,dev); ck(G.hb_sgu(P(z),P(s.DS[i,"d"]),P(q_[0]),P(q_[1]),N,d,wr(d,N))); y=lin(q_,w["d"])
        return x.add_(y)          # the final norm is left to the head, which needs only some rows
    def compute_logits(s,h): on_stream(); return lin(ang(h.contiguous(),None,s.nf,s.DS[-1,"h"]),s.hw)

# HB forward pass with the ordinary BF16 derivative: attention, and the linear layers of Qwen3-0.6B
exec(open("experiments/common8.py").read())
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
import math
NAME="Qwen/Qwen3-0.6B"; w8=W8(NAME,("stock",)); DS=getD(w8,"0.6B",make=True); tok=w8.tok; H,KV=w8.H,w8.KV; del w8.S,w8.head; torch.cuda.empty_cache(); torch.set_grad_enabled(True)
ATT=["flash"]; LIN=["bf16"]
def rep(k,h): return k.repeat_interleave(h//k.shape[1],1)
def fwd(kind,q,k,v):
    B,h,L,_=q.shape
    if kind=="hb": f=lambda x:x.reshape(-1,D).contiguous(); return hatt("hb",f(q),f(k),f(v),B,h,k.shape[1],L).view(B,h,L,D)
    if kind=="eager":
        s=(q@rep(k,h).transpose(2,3))/math.sqrt(D); m=torch.full((L,L),torch.finfo(s.dtype).min,dtype=s.dtype,device=dev).triu(1); return F.softmax(s+m,-1,dtype=torch.float32).to(q.dtype)@rep(v,h)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION): return F.scaled_dot_product_attention(q,rep(k,h),rep(v,h),is_causal=True)
class Att(torch.autograd.Function):
    @staticmethod
    def forward(c,q,k,v,kind): c.save_for_backward(q,k,v); return fwd(kind,q,k,v)
    @staticmethod
    def backward(c,g):
        with torch.enable_grad(): x=[t.detach().requires_grad_() for t in c.saved_tensors]; y=fwd("flash",*x)
        return (*torch.autograd.grad(y,x,g),None)
def ref_att(q,k,v):
    h,L=q.shape[1],q.shape[2]; s=(q@rep(k,h).transpose(2,3))/math.sqrt(D); s=s.masked_fill(torch.ones(L,L,dtype=torch.bool,device=dev).triu(1),-float("inf")); return torch.softmax(s,-1)@rep(v,h)
def attn(module,q,k,v,mask,**kw): return (ref_att(q,k,v) if q.dtype==torch.float32 else Att.apply(q,k,v,ATT[0])).transpose(1,2).contiguous(),None
ALL_ATTENTION_FUNCTIONS["abc"]=attn
GRID={}                          # integer weights of the current step; cleared whenever the weights change
class Lin(torch.autograd.Function):
    @staticmethod
    def forward(c,x,w,key):
        c.save_for_backward(x,w); d=x.shape[-1]
        if id(w) not in GRID or GRID[id(w)][1]!=w._version: GRID[id(w)]=(prepw(w.detach(),DS[key],2),w._version)
        return wlin(prepw(x.detach().reshape(-1,d).contiguous(),DS[key]),GRID[id(w)][0]).view(*x.shape[:-1],w.shape[0])
    @staticmethod
    def backward(c,g): x,w=c.saved_tensors; return g@w,g.reshape(-1,g.shape[-1]).T@x.reshape(-1,x.shape[-1]),None
def lin_fwd(mod,key): return lambda x: Lin.apply(x,mod.weight,key) if LIN[0]=="hb" and x.dtype==BF else F.linear(x,mod.weight)
def load(dt):
    m=AutoModelForCausalLM.from_pretrained(NAME,dtype=BF).to(dt).to(dev); m.config._attn_implementation="abc"; m.model.config._attn_implementation="abc"; m.config.use_cache=False; m.train(); r=m.model.rotary_emb; r.inv_freq=(1.0/(w8.th**(torch.arange(0,128,2,dtype=torch.float64)/128))).to(dev).float()
    for i,l in enumerate(m.model.layers):
        l.self_attn.config._attn_implementation="abc"; a,f=l.self_attn,l.mlp
        for mod,key in((a.q_proj,"a"),(a.k_proj,"a"),(a.v_proj,"a"),(a.o_proj,"o"),(f.gate_proj,"m"),(f.up_proj,"m"),(f.down_proj,"d")): mod.forward=lin_fwd(mod,(i,key))
    m.lm_head.forward=lin_fwd(m.lm_head,(-1,"h")); return m
def loss(m,X,per=False):         # X [B, L+1]: every position predicts the next token; L is a multiple of 64
    h=m.model(input_ids=X[:,:-1],attention_mask=None,use_cache=False).last_hidden_state.reshape(-1,m.config.hidden_size); y=X[:,1:].reshape(-1); f=lambda a,b: F.cross_entropy(m.lm_head(a).float(),b,reduction="none")
    nl=torch.cat([checkpoint(f,h[i:i+512],y[i:i+512],use_reentrant=False) for i in range(0,len(y),512)]); return nl if per else nl.mean()
MODES={"bf16":("flash","bf16"),"eager":("eager","bf16"),"hb_att":("hb","bf16"),"hb":("hb","hb")}
def mode(k): ATT[0],LIN[0]=MODES[k]
from datasets import load_dataset
def text(split,n=None): return torch.tensor(tok("\n".join(load_dataset("Salesforce/wikitext","wikitext-2-raw-v1",split=split)["text"])[:n]).input_ids)

# every input of the two functions that IEEE 754 does not fix: rsqrtf (2^32 bit patterns), expf (2^32), SiLU on BF16 (65,536); and a table of rsqrtf for a GPU without it
import ctypes,subprocess,hashlib,json,time,numpy as np,torch,os
os.chdir(os.environ.get("HB_ROOT",os.getcwd())); os.makedirs("out",exist_ok=True); P=lambda t: ctypes.c_void_p(t.data_ptr()); dev="cuda"
open("x1.cu","w").write('''#include <cuda_runtime.h>
#include <stdint.h>
template<int F> __global__ void f(uint32_t b,uint32_t*o){uint32_t i=blockIdx.x*256+threadIdx.x;float x=__uint_as_float(b+i);float y=F==0?rsqrtf(x):expf(x);uint32_t u=__float_as_uint(y);if(y!=y)u=0x7fc00000u;o[i]=u;}
__global__ void s(uint16_t*o){uint32_t i=blockIdx.x*256+threadIdx.x;float x=__uint_as_float(i<<16),y=x/(1.f+expf(-x));uint32_t a=__float_as_uint(y);a=(a+0x7fffu+((a>>16)&1u))>>16;o[i]=y!=y?0x7fc0:a;}
extern "C" int run(int k,uint32_t b,uint32_t*o,int n){if(k==0)f<0><<<n/256,256>>>(b,o);else if(k==1)f<1><<<n/256,256>>>(b,o);else s<<<256,256>>>((uint16_t*)o);cudaDeviceSynchronize();return cudaGetLastError();}''')
a,b=torch.cuda.get_device_capability(); r=subprocess.run(f"/usr/local/cuda/bin/nvcc -O3 --fmad=false -shared -Xcompiler -fPIC -arch=sm_{a}{b} -o x1.so x1.cu",shell=True,capture_output=True,text=True); print(r.stderr[-500:]); L=ctypes.CDLL("./x1.so")
log=lambda **k: print("OP "+json.dumps(k),flush=True); GP=torch.cuda.get_device_name(0); N=1<<26; o=torch.empty(N,dtype=torch.int32,device=dev)
for k,nm in((0,"rsqrtf"),(1,"expf")):
    t=time.time(); h=hashlib.sha256()
    for c in range(64): assert L.run(k,ctypes.c_uint32(c*N),P(o),N)==0; h.update(o.cpu().numpy().tobytes())
    log(gpu=GP,function=nm,inputs=2**32,sha256=h.hexdigest()[:16],sec=round(time.time()-t,1))
s=torch.empty(65536,dtype=torch.int16,device=dev); L.run(2,ctypes.c_uint32(0),P(s),0); x=torch.arange(65536,dtype=torch.int32).to(torch.int16).view(torch.bfloat16); d=x.double(); t=d/(1+torch.exp(-d)); m,e=torch.frexp(t)
c=torch.ldexp(torch.round(m*256)/256,e).float().to(torch.bfloat16); g=s.cpu().view(torch.bfloat16); ok=~(torch.isnan(c)&torch.isnan(g)); bad=((c.view(torch.int16)!=s.cpu())&ok).nonzero()[:,0]; p=torch.nn.functional.silu(x.to(dev)).cpu(); okp=~(torch.isnan(p)&torch.isnan(g))
log(gpu=GP,function="silu_bf16",inputs=65536,sha256=hashlib.sha256(s.cpu().numpy().tobytes()).hexdigest()[:16],not_correctly_rounded=len(bad),range_of_those=[float(x[bad].min()),float(x[bad].max())] if len(bad) else None,differs_from_torch=int(((p.view(torch.int16)!=s.cpu())&okp).sum()))
# rsqrtf for x in [1,4): 2^24 values; every other normal x follows by the exact scaling rsqrt(4^k x) = 2^-k rsqrt(x)
assert L.run(0,ctypes.c_uint32(0x3f800000),P(o),1<<24)==0; T=o[:1<<24].clone(); xi=(torch.arange(1<<24,device=dev,dtype=torch.int64)+0x3f800000).to(torch.int32).view(torch.float32).double(); cr=(1/torch.sqrt(xi)).float().view(torch.int32); df=(T-cr); bad=0
for k in range(-62,62):
    L.run(0,ctypes.c_uint32(0x3f800000+(2*k<<23)),P(o),1<<24); bad+=int((o[:1<<24]!=T-(k<<23)).sum())
log(gpu=GP,rsqrtf_ulp_from_correct={int(v):int((df==v).sum()) for v in df.unique()},scaling_exceptions=bad); np.savez_compressed("out/x1_tables.npz",rsqrt=df.to(torch.int8).cpu().numpy(),silu=s.cpu().numpy())

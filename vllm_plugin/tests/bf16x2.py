# every input of the packed BF16 instructions against the plain formula.  Build first, in this folder:
#   nvcc -O3 --fmad=false -std=c++17 -shared -Xcompiler -fPIC -gencode arch=compute_90,code=sm_90 -gencode arch=compute_120,code=sm_120 -o bf16x2.so bf16x2.cu
import signal; signal.alarm(100)
import ctypes,json,os,torch,time
L=ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),"bf16x2.so")); t=time.time()
for w,n in enumerate(("FP32 to BF16, all 2^32","product, all pairs","sum, all pairs","maximum, all pairs","SiLU a (ftz reciprocal)","SiLU b","SiLU c (one correction)","SiLU d (expf)")):
    o=(ctypes.c_uint64*2)(); f=(ctypes.c_uint32*64)(); r=L.f90_run(w,o,f); print("OP "+json.dumps(dict(gpu=torch.cuda.get_device_name(0)[:22],what=n,err=r,different=o[0],of_these_subnormal_or_zero=o[1],examples=[[hex(f[1+3*i+j]) for j in range(3)] for i in range(min(f[0],5))],sec=round(time.time()-t,1))),flush=True)

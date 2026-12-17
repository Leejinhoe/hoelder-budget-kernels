# the whole A100 session: default clock only.  Bits are compared while vLLM installs; nothing else runs while times are taken
import subprocess,time
E="export CLOCKS=default CLOCK=default; "
def r(c,n): t=time.time(); print("OP "+'{"part": "%s"}'%n,flush=True); subprocess.run(E+c+" 2>&1",shell=True); print("OP "+'{"part_seconds": %d, "of": "%s"}'%(time.time()-t,n),flush=True)
I=subprocess.Popen("(pip install -q uv; uv venv -q /content/vl --python 3.12; uv pip install -q --python /content/vl/bin/python vllm==0.35.0 datasets) > vinst.log 2>&1",shell=True)
for t in("1.7B","4B"): r(f"MODEL=Qwen3-{t} BS=32 python -u experiments/t27_cross_fused.py","bits "+t)
I.wait(); r("tail -2 vinst.log; /content/vl/bin/python -c 'import vllm;print(vllm.__version__)' 2>&1 | tail -1","install")
for t in("1.7B","4B"): r(f"MODEL=Qwen3-{t} PART=prompts python -u experiments/t15_against_vllm.py","prompts "+t)
r("TILES=,0,1,2,4,5,9 python -u experiments/t24_speed.py","hb speed")
for t in("1.7B","4B"):
    r(f"MODEL=Qwen3-{t} PART=speed,cross /content/vl/bin/python -u experiments/t14_vllm.py","vllm speed "+t)
    r(f"MODEL=Qwen3-{t} VLLM_BATCH_INVARIANT=1 PART=speed,cross,prob /content/vl/bin/python -u experiments/t14_vllm.py","vllm bit-fixed "+t)
    r(f"MODEL=Qwen3-{t} PART=speed SYSL=stock python -u experiments/t15_against_vllm.py","sdpa speed "+t)
for t in("1.7B","4B"): r(f"MODEL=Qwen3-{t} PROMPTS=1 /content/vl/bin/python -u experiments/t17_vllm_parts.py","vllm gpu time "+t)
for t in("1.7B","4B"): r(f"SYSL=stock,hb MODEL=Qwen3-{t} python -u experiments/t12_cross.py","L4 texts scored here "+t)

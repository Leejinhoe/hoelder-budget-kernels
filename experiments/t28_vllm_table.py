# why bit-fixed vLLM differs between the L4 and the A100 on the 1.7B model: its matrix product takes tile sizes from a table per GPU generation.  Here the A100 is made to use the L4's table ("ada")
import subprocess,os
F="/content/vl/lib/python3.12/site-packages/vllm/model_executor/determinism/batch_invariant_configs.py"; s=open(F).read(); a="    if capability is None:\n        return None\n"; i=s.index("def _get_tuned_matmul_arch_family"); j=s.index(a,i); k='    import os as _os\n    if _os.environ.get("FORCE_FAMILY"):\n        return _os.environ["FORCE_FAMILY"]\n'
if "FORCE_FAMILY" not in s: open(F,"w").write(s[:j]+k+s[j:])
print("OP "+'{"part": "bit-fixed vLLM with the L4 table"}',flush=True)
subprocess.run("FORCE_FAMILY=ada MODEL=Qwen3-1.7B VLLM_BATCH_INVARIANT=1 PART=cross /content/vl/bin/python -u experiments/t14_vllm.py 2>&1",shell=True)
subprocess.run("CLOCK=default python -u experiments/t25_parts.py 2>&1",shell=True)

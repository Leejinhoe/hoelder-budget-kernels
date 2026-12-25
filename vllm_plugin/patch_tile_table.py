# Lets the environment variable FORCE_FAMILY choose the tile table of vLLM's batch-invariant mode (FORCE_FAMILY=ada: the L4 table on every GPU).
# Nothing else in vLLM changes.  Run it with the Python of the vLLM 0.35.0 environment.
import os,vllm
F=os.path.join(os.path.dirname(vllm.__file__),"model_executor/determinism/batch_invariant_configs.py"); s=open(F).read()
a="    if capability is None:\n        return None\n"; i=s.index("def _get_tuned_matmul_arch_family"); j=s.index(a,i)
k='    import os as _os\n    if _os.environ.get("FORCE_FAMILY"):\n        return _os.environ["FORCE_FAMILY"]\n'
if "FORCE_FAMILY" not in s: open(F+".t","w").write(s[:j]+k+s[j:]); os.replace(F+".t",F)
print("patched",F)

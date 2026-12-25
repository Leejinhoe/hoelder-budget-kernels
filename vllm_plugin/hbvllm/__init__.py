# vLLM plugin (entry point group vllm.general_plugins).  HB=1 replaces the Qwen3 model class; without it vLLM runs untouched.
import os
def register():
    if os.environ.get("HB")=="1":
        from vllm import ModelRegistry
        ModelRegistry.register_model("Qwen3ForCausalLM","hbvllm.model:HBQwen3ForCausalLM")

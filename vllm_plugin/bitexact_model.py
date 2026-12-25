import torch,json,os,sys,glob
from bitexact.exact.consts import build,summary
name,out=sys.argv[1:3]; hf=glob.glob(f"/root/.cache/huggingface/hub/models--{name.replace('/','--')}/snapshots/*")[0]; c=build(hf,device="cpu"); print(summary(c)); os.makedirs(out,exist_ok=True); torch.save(c,out+"/const.pt"); os.system(f"{sys.executable} -m bitexact.vllm_plugin.make_model_dir --hf {hf} --const {out}/const.pt --out {out}")

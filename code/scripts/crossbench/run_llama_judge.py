"""Resume the Llama-3.3-70B-AWQ download (idempotent) then run it as the 2nd independent
adjudicator on the SAME Arena-Hard audit cells, writing arena_audit_llama*.csv."""
import os
import subprocess
import sys
from pathlib import Path

SCRATCH = os.environ.get("RC_SCRATCH", os.path.join(os.getcwd(), ".rc_scratch", "tmp"))
os.environ.update({
    "HF_HOME": os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")),
    "HF_ENDPOINT": os.environ.get("HF_ENDPOINT", "https://huggingface.co"),
    "TMPDIR": SCRATCH, "VLLM_USE_MODELSCOPE": "False", "VLLM_LOGGING_LEVEL": "WARNING",
})
Path(SCRATCH).mkdir(parents=True, exist_ok=True)
LOCAL = "rankcert/data_store/models/llama-3.3-70b-instruct-awq"

from huggingface_hub import snapshot_download
print("resuming Llama-3.3-70B-AWQ download...", flush=True)
snapshot_download("casperhansen/llama-3.3-70b-instruct-awq", local_dir=LOCAL,
                  endpoint=os.environ.get("HF_ENDPOINT", "https://huggingface.co"), max_workers=8)
print("download complete; launching 2nd-judge audit", flush=True)

env = dict(os.environ)
env.update({"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "1"),
            "RC_TP": "1", "RC_AUDIT_POS": "16", "RC_AUDIT_NEG": "16",
            "RC_JUDGE": LOCAL, "RC_AUDIT_OUT": "outputs/arena_audit_llama.csv"})
rc = subprocess.run(["python", "scripts/crossbench/run_arenahard_audit.py"], env=env).returncode
print(f"llama audit exit {rc}", flush=True)

"""Modal smoke test: one GPU container, prints the GPU and torch version. Run: modal run modal_hello.py"""
import modal

image = modal.Image.debian_slim(python_version="3.12").pip_install("torch==2.11.0")
app = modal.App("rc-hack-hello", image=image)


@app.function(gpu="T4", timeout=300)
def hello():
    import subprocess

    import torch
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    return f"{out} | torch {torch.__version__} cuda {torch.cuda.is_available()}"


@app.local_entrypoint()
def main():
    print(hello.remote())

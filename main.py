# main.py
from fastapi import FastAPI
from pydantic import BaseModel
import torch
import dnnlib
import legacy
from PIL import Image
import numpy as np
import io, base64
import os
from fastapi.staticfiles import StaticFiles

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # disable GPU

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")

device = torch.device("cpu")

# ✅ Load model already as float32 (fix Half issue)
with dnnlib.util.open_url("model/network-snapshot-000700.pkl") as f:
    data = legacy.load_network_pkl(f)

G = data["G_ema"].to(device, dtype=torch.float32).eval()

# ✅ Force convert ALL params + buffers to float32
for p in G.parameters():
    p.data = p.data.to(torch.float32)
for b in G.buffers():
    if torch.is_floating_point(b):
        b.data = b.data.to(torch.float32)

class SeedInput(BaseModel):
    seed: int

@app.post("/generate")
def generate_image(input: SeedInput):
    global G
    try:
        torch.set_grad_enabled(False)  # ✅ speed up inference
        torch.manual_seed(input.seed)

        z = torch.randn(1, G.z_dim, dtype=torch.float32, device=device)
        G = G.float()  # convert weights that are half precision to fp32
        img = G(z, c=None, force_fp32=True)
        # img = G(z, c=None, truncation_psi=1.0, noise_mode='const')

        img = (img.clamp(-1,1) + 1) * 127.5
        img = img.permute(0,2,3,1).to(torch.uint8)[0].cpu().numpy()

        buffer = io.BytesIO()
        Image.fromarray(img).save(buffer, format="PNG")
        img_str = base64.b64encode(buffer.getvalue()).decode()

        return {"seed": input.seed, "image_base64": img_str}

    except Exception as e:
        return {"error": str(e)}

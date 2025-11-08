import torch
import dnnlib
import legacy
import sys

if len(sys.argv) < 3:
    print("Usage: python convert_pkl_fp32.py input.pkl output.pkl")
    exit()

input_pkl = sys.argv[1]
output_pkl = sys.argv[2]

print(f"🔍 Loading: {input_pkl}")
with dnnlib.util.open_url(input_pkl) as f:
    data = legacy.load_network_pkl(f)

G = data["G_ema"].to(torch.float32)
D = data.get("D", None)

# ✅ convert all params + buffers to float32
for p in G.parameters():
    p.data = p.data.float()
for b in G.buffers():
    if torch.is_floating_point(b):
        b.data = b.data.float()

if D is not None:
    D = D.to(torch.float32)
    for p in D.parameters():
        p.data = p.data.float()
    for b in D.buffers():
        if torch.is_floating_point(b):
            b.data = b.data.float()

data_out = {"G_ema": G, "D": D}

print(f"💾 Saving FP32 model to: {output_pkl}")
torch.save(data_out, output_pkl)
print("✅ Done! Model converted to FP32 and safe for CPU inference.")

from diffusers import StableDiffusionPipeline
import torch
from pathlib import Path

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

MODEL_ID = "runwayml/stable-diffusion-v1-5"

prompt = (
    "square modular post-apocalyptic game tile, ruined industrial settlement, "
    "flat ground perimeter, no visible underside, no pedestal, centered composition, "
    "semi-isometric strategy game asset, wasteland road, scrap buildings, "
    "nothing cropped, clean outer edges, modular tile"
)

negative_prompt = (
    "cube base, pedestal, visible underside, cropped mountain, cropped building, "
    "cut off edges, heavy drop shadow, floating diorama, text, watermark, ui"
)

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

print(f"Using device: {device}")

pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=dtype,
    safety_checker=None,
)
pipe = pipe.to(device)

if device == "cuda":
    pipe.enable_attention_slicing()

image = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    num_inference_steps=30,
    guidance_scale=8.0,
    width=768,
    height=768,
).images[0]

output_path = OUTPUT_DIR / "generated_tile_test.png"
image.save(output_path)

print(f"Image saved to: {output_path}")
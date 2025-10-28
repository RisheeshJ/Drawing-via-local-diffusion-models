from langchain_community.llms import Ollama

from diffusers import StableDiffusionPipeline
import torch, subprocess

# 1️⃣ Load your local LLM (Ollama model)
llm = Ollama(model="gemma3:1b")  # change to your installed model

# 2️⃣ Get user input
user_prompt = input("Enter your drawing idea: ")

# 3️⃣ Use LLM to refine the image generation prompt
refined_prompt = llm.invoke(
    f"Convert this idea into a clear, vivid art prompt suitable for AI image generation: {user_prompt}"
)
print("\n🎨 Refined prompt:", refined_prompt, "\n")

# 4️⃣ Load a local Stable Diffusion model (small, fast one)
# First time it will download automatically (e.g., runwayml/stable-diffusion-v1-5)
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
)
pipe = pipe.to("cuda" if torch.cuda.is_available() else "cpu")

# 5️⃣ Generate the image
image = pipe(refined_prompt).images[0]

# 6️⃣ Save and open in MS Paint
image.save("ai_generated.png")
print("✅ Image saved as ai_generated.png")

subprocess.Popen(["mspaint", "ai_generated.png"])

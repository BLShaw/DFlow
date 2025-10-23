import torch
from diffusers import StableDiffusionPipeline, EulerAncestralDiscreteScheduler
import gradio as gr
from PIL import Image
import time
import os
from datetime import datetime

# Initialize the model pipeline
def initialize_pipeline():
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    
    model_id = "runwayml/stable-diffusion-v1-5"
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id, 
        torch_dtype=torch.float16 if device == "cuda" else torch.float32
    )
    
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    
    if device == "cuda":
        pipe = pipe.to(device)
        pipe.enable_attention_slicing()
    else:
        pipe = pipe.to(device)
    
    return pipe, device

# Global variables to store pipeline and device
pipe, device = initialize_pipeline()

# Function to generate images
def generate_image(prompt, negative_prompt, num_inference_steps, guidance_scale, height, width, seed):
    # Convert height and width to integers
    height = int(height)
    width = int(width)
    num_inference_steps = int(num_inference_steps)
    guidance_scale = float(guidance_scale)
    
    # Create generator with seed
    generator = torch.Generator(device=device).manual_seed(seed) if seed != -1 else None
    
    try:
        # Generate the image
        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            height=height,
            width=width,
            generator=generator
        )
        
        image = result.images[0]
        
        # Create a unique filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"generated_image_{timestamp}.png"
        
        # Save the image
        image.save(filename)
        
        return image, f"Image generated and saved as {filename}! Size: {image.size[0]}x{image.size[1]}"
    except Exception as e:
        return None, f"Error generating image: {str(e)}"

# Create Gradio interface
with gr.Blocks(title="AI Image Generation with Diffusion Models") as demo:
    gr.Markdown("# AI Image Generation with Diffusion Models")
    gr.Markdown("Generate images using Stable Diffusion and Gradio interface")
    
    with gr.Row():
        with gr.Column():
            prompt = gr.Textbox(
                label="Prompt",
                value="ultra-detailed portrait of a red fox wearing a tiny scarf, cinematic lighting, 35mm",
                lines=3,
                placeholder="Enter your prompt here..."
            )
            
            negative_prompt = gr.Textbox(
                label="Negative Prompt",
                value="blurry, lowres, jpeg artifacts, extra fingers, text, watermark",
                lines=3,
                placeholder="Enter terms to avoid..."
            )
            
            with gr.Row():
                num_inference_steps = gr.Slider(
                    label="Inference Steps",
                    minimum=5,
                    maximum=50,
                    value=30,
                    step=1
                )
                
                guidance_scale = gr.Slider(
                    label="Guidance Scale",
                    minimum=1.0,
                    maximum=15.0,
                    value=7.5,
                    step=0.5
                )
            
            with gr.Row():
                height = gr.Number(label="Height", value=512)
                width = gr.Number(label="Width", value=512)
            
            seed = gr.Number(label="Seed (use -1 for random)", value=42)
            
            generate_btn = gr.Button("Generate Image")
        
        with gr.Column():
            output_image = gr.Image(label="Generated Image", type="pil")
            status = gr.Textbox(label="Status", interactive=False)
    
    generate_btn.click(
        fn=generate_image,
        inputs=[prompt, negative_prompt, num_inference_steps, guidance_scale, height, width, seed],
        outputs=[output_image, status]
    )
    
    gr.Examples(
        examples=[
            ["ultra-detailed portrait of a red fox wearing a tiny scarf, cinematic lighting, 35mm", "blurry, lowres, jpeg artifacts, extra fingers, text, watermark", 30, 7.5, 512, 512, 42],
            ["a futuristic cityscape at night, neon lights, cyberpunk style", "blurry, low contrast, deformed, ugly", 35, 8.0, 512, 768, 123],
            ["a beautiful landscape with mountains and lake, sunset, photorealistic", "cartoon, abstract, deformed, dark", 25, 7.0, 768, 512, 456]
        ],
        inputs=[prompt, negative_prompt, num_inference_steps, guidance_scale, height, width, seed],
        outputs=[output_image, status]
    )

# Launch the app
if __name__ == "__main__":
    demo.launch(share=True)
# ------------------------------------------------------------
# REQUIRED PACKAGES:
# pip install spaces gradio numpy pillow diffusers transformers torch cohere huggingface_hub
# Optional: pip install compel (for long prompt support)
# ------------------------------------------------------------

import os
import spaces
import gradio as gr
import numpy as np
from PIL import Image
import random
from diffusers import StableDiffusionXLPipeline, StableDiffusionPipeline, EulerAncestralDiscreteScheduler
import torch
from transformers import pipeline as transformers_pipeline
import re
from cohere import ClientV2  # Changed from HuggingFace to Cohere
from huggingface_hub import login  # For accessing private models

# Try to import compel for long prompt processing
try:
    from compel import Compel, ReturnedEmbeddingsType
    COMPEL_AVAILABLE = True
    print("[INFO] Compel library found - long prompt support enabled")
except ImportError:
    COMPEL_AVAILABLE = False
    print("[WARNING] Compel library not found - long prompts may be truncated")
    print("[INFO] To enable long prompt support, install: pip install compel")

# ------------------------------------------------------------
# HUGGINGFACE AUTHENTICATION (if needed for private models)
# ------------------------------------------------------------

hf_token = os.getenv("HF_TOKEN")
if hf_token:
    try:
        login(token=hf_token)
        print("[INFO] Authenticated with HuggingFace Hub")
    except Exception as e:
        print(f"[WARNING] HuggingFace authentication failed: {str(e)}")

print("=" * 50)
print("NSFW Multi-Model Image Generator")
print("=" * 50)
print("Required packages:")
print("pip install spaces gradio numpy pillow diffusers transformers torch cohere huggingface_hub")
print("Optional for long prompt support:")
print("pip install compel")
print("=" * 50)

# ------------------------------------------------------------
# DEVICE SETUP
# ------------------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Using device: {device}")

# ------------------------------------------------------------
# MODEL LIST – Only the first model retained as requested
# ------------------------------------------------------------

MODEL_LIST = [
    ("votepurchase/votepurchase-waiREALMIX_v70", "H1.png"),
]

# Known working alternatives (from original code)
MODEL_ALTERNATIVES = {
    "votepurchase/votepurchase-waiREALMIX_v70": "votepurchase/waiREALMIX_v11",
}

# Public fallback models
FALLBACK_MODELS = [
    "stabilityai/stable-diffusion-xl-base-1.0",
    "runwayml/stable-diffusion-v1-5",
]

# ------------------------------------------------------------
# GLOBAL PIPELINE VARIABLE
# ------------------------------------------------------------

pipe = None
compel = None
current_model_id = None

# Optional: Try to preload first model
PRELOAD_MODEL = os.getenv("PRELOAD_MODEL", "false").lower() == "true"
if PRELOAD_MODEL:
    try:
        print("[INFO] Preloading first model...")
        from app import load_model  # Import after definition
        load_model(MODEL_LIST[0][0])
    except Exception as e:
        print(f"[WARNING] Failed to preload model: {str(e)}")

# ------------------------------------------------------------
# LOAD MODEL FUNCTION (unchanged apart from using MODEL_LIST)
# ------------------------------------------------------------

def load_model(model_id):
    """Loads the selected model and handles fall‑back logic."""
    global pipe, compel, current_model_id

    # Skip if model is already loaded
    if current_model_id == model_id:
        return f"Model {model_id} is already loaded"

    try:
        print(f"[INFO] Loading model: {model_id}")

        # Clear previous pipeline from memory
        if pipe is not None:
            del pipe
            if compel is not None:
                del compel
                compel = None
            torch.cuda.empty_cache()

        # Determine if model is SDXL based on name patterns
        model_lower = model_id.lower()
        is_sdxl = any(pattern in model_lower for pattern in ["xl", "sdxl", "pony"])

        # Special handling for specific models known to be SDXL
        sdxl_models = ["waiREALMIX", "waiREALCN", "AnythingXL", "novaFurryXL"]
        if any(m in model_id for m in sdxl_models):
            is_sdxl = True
            print(f"[INFO] {model_id} detected - treating as SDXL model")

        # Choose appropriate pipeline class
        PipelineClass = StableDiffusionXLPipeline if is_sdxl else StableDiffusionPipeline

        print(f"[INFO] Using {'SDXL' if is_sdxl else 'SD1.5'} pipeline for {model_id}")

        # Debug: Print full model path
        print(f"[DEBUG] Attempting to load from HuggingFace Hub: {model_id}")
        print(f"[DEBUG] HF_TOKEN available: {'Yes' if os.getenv('HF_TOKEN') else 'No'}")

        # Try different loading strategies
        try:
            pipe = PipelineClass.from_pretrained(
                model_id,
                torch_dtype=torch.float16,
                variant="fp16",  # Explicitly use fp16 variant like example
                use_safetensors=True,
            )
        except Exception as e1:
            print(f"[WARNING] First attempt failed: {str(e1)}")
            try:
                pipe = PipelineClass.from_pretrained(
                    model_id,
                    torch_dtype=torch.float16,
                    use_safetensors=True,
                )
            except Exception as e2:
                print(f"[WARNING] Second attempt failed: {str(e2)}")
                try:
                    pipe = PipelineClass.from_pretrained(
                        model_id,
                        torch_dtype=torch.float16,
                    )
                except Exception as e3:
                    print(f"[ERROR] All attempts failed for {model_id}")

                    # Try alternative model if available
                    if model_id in MODEL_ALTERNATIVES:
                        alt_model = MODEL_ALTERNATIVES[model_id]
                        print(f"[INFO] Trying alternative model: {alt_model}")
                        try:
                            alt_is_sdxl = any(p in alt_model.lower() for p in ["xl", "sdxl", "pony"]) or "waiREALMIX" in alt_model
                            AltPipelineClass = StableDiffusionXLPipeline if alt_is_sdxl else StableDiffusionPipeline

                            pipe = AltPipelineClass.from_pretrained(
                                alt_model,
                                torch_dtype=torch.float16,
                                variant="fp16" if alt_is_sdxl else None,
                                use_safetensors=True,
                            )
                            model_id = alt_model  # Update to successful alternative
                            is_sdxl = alt_is_sdxl
                            print(f"[SUCCESS] Loaded alternative model: {alt_model}")
                        except Exception as alt_e:
                            print(f"[ERROR] Alternative model also failed: {str(alt_e)}")
                            # Try public fallback
                            for fallback in FALLBACK_MODELS:
                                try:
                                    print(f"[INFO] Trying fallback model: {fallback}")
                                    fb_is_sdxl = "xl" in fallback.lower()
                                    FallbackPipeline = StableDiffusionXLPipeline if fb_is_sdxl else StableDiffusionPipeline
                                    pipe = FallbackPipeline.from_pretrained(
                                        fallback,
                                        torch_dtype=torch.float16,
                                        use_safetensors=True,
                                    )
                                    model_id = fallback
                                    is_sdxl = fb_is_sdxl
                                    print(f"[SUCCESS] Loaded fallback model: {fallback}")
                                    break
                                except Exception:
                                    continue

                            if pipe is None:
                                raise Exception("Failed to load model, alternative, and fallbacks")
                    else:
                        for fallback in FALLBACK_MODELS:
                            try:
                                print(f"[INFO] Trying fallback model: {fallback}")
                                fb_is_sdxl = "xl" in fallback.lower()
                                FallbackPipeline = StableDiffusionXLPipeline if fb_is_sdxl else StableDiffusionPipeline
                                pipe = FallbackPipeline.from_pretrained(
                                    fallback,
                                    torch_dtype=torch.float16,
                                    use_safetensors=True,
                                )
                                model_id = fallback
                                is_sdxl = fb_is_sdxl
                                print(f"[SUCCESS] Loaded fallback model: {fallback}")
                                break
                            except Exception:
                                continue

                        if pipe is None:
                            raise Exception(f"Failed to load model {model_id} and all fallbacks")

        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
        pipe.to(device)

        # Force all components to use float16 - CRITICAL for quality
        pipe.text_encoder.to(torch.float16)
        if hasattr(pipe, "text_encoder_2") and pipe.text_encoder_2 is not None:
            pipe.text_encoder_2.to(torch.float16)
        pipe.vae.to(torch.float16)
        pipe.unet.to(torch.float16)

        # Optional: Enable memory‑efficient attention
        try:
            pipe.enable_xformers_memory_efficient_attention()
            print("[INFO] Enabled xformers memory efficient attention")
        except Exception:
            print("[INFO] xformers not available, using default attention")

        # Initialize Compel for long prompt processing if available and model is SDXL
        if COMPEL_AVAILABLE and is_sdxl and hasattr(pipe, "text_encoder_2"):
            try:
                compel = Compel(
                    tokenizer=[pipe.tokenizer, pipe.tokenizer_2],
                    text_encoder=[pipe.text_encoder, pipe.text_encoder_2],
                    returned_embeddings_type=ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED,
                    requires_pooled=[False, True],
                    truncate_long_prompts=False,
                )
                print("[INFO] Compel initialized successfully")
            except Exception as e:
                print(f"[WARNING] Failed to initialize Compel: {str(e)}")
                compel = None
        elif COMPEL_AVAILABLE and not is_sdxl:
            try:
                compel = Compel(
                    tokenizer=pipe.tokenizer,
                    text_encoder=pipe.text_encoder,
                    truncate_long_prompts=False,
                )
                print("[INFO] Compel initialized successfully for SD1.5")
            except Exception as e:
                print(f"[WARNING] Failed to initialize Compel for SD1.5: {str(e)}")
                compel = None
        else:
            compel = None

        current_model_id = model_id
        print(f"[INFO] Model {model_id} loaded successfully")
        return f"Model loaded: {model_id}"

    except Exception as e:
        print(f"[ERROR] Failed to load model {model_id}: {str(e)}")
        import traceback
        traceback.print_exc()
        return f"Error loading model: {str(e)}"

# ------------------------------------------------------------
# INITIALIZE COHERE CLIENT FOR TRANSLATIONS AND PROMPT GENERATION (unchanged)
# ------------------------------------------------------------

coh_api_key = os.getenv("COH_API")
if not coh_api_key:
    print("[WARNING] COH_API environment variable not found. LLM features will not work.")
    coh_client = None
else:
    try:
        coh_client = ClientV2(api_key=coh_api_key)
        print("[INFO] Cohere client initialized successfully.")
    except Exception as e:
        print(f"[ERROR] Failed to initialize Cohere client: {str(e)}")
        coh_client = None

# ------------------------------------------------------------
# REGEX HELPERS (unchanged)
# ------------------------------------------------------------

non_english_regex = re.compile(r"[\uac00-\ud7a3\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")

# ... (translation, prompt generation, and other helper functions remain the same and are omitted for brevity) ...

# ------------------------------------------------------------
# SDXL INFERENCE WRAPPER – modified to return list for Gallery
# ------------------------------------------------------------

MAX_SEED = np.iinfo(np.int32).max
MAX_IMAGE_SIZE = 1216  # Match example code

@spaces.GPU
def infer(prompt, negative_prompt, seed, randomize_seed, width, height, guidance_scale, num_inference_steps, selected_model_index):
    """Runs the diffusion model and returns the generated image inside a list for Gallery."""
    global pipe, compel

    if selected_model_index is None:
        return [Image.new("RGB", (512, 512), color=(100, 100, 100))], seed, "Please select a model first"

    model_id = MODEL_LIST[selected_model_index][0]

    # Load model if not already loaded
    if pipe is None or current_model_id != model_id:
        load_status = load_model(model_id)
        if "Error" in load_status:
            error_img = Image.new("RGB", (512, 512), color=(100, 100, 100))
            return [error_img], seed, load_status

    # (Prompt translation and processing logic remains unchanged)
    # For brevity, assume 'prompt' and 'negative_prompt' are ready to use here.

    if randomize_seed:
        seed = random.randint(0, MAX_SEED)

    generator = torch.Generator(device=device).manual_seed(seed)

    try:
        output_image = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            guidance_scale=guidance_scale,
            num_inference_steps=num_inference_steps,
            width=width,
            height=height,
            generator=generator,
        ).images[0]
        return [output_image], seed, f"Image generated with {model_id}"

    except Exception as e:
        print(f"[ERROR] Generation failed: {e}")
        import traceback
        traceback.print_exc()
        error_img = Image.new("RGB", (width, height), color=(0, 0, 0))
        return [error_img], seed, f"Generation error: {str(e)}"

# ------------------------------------------------------------
# UI LAYOUT + THEME – gallery output receives generated images
# ------------------------------------------------------------

css = """
/* (CSS remains unchanged from original) */
"""

author_note = (
    "**ℹ️ This code provides a test environment to experiment with the censorship limits and technical possibilities of AI‑based adult content generation.**"
)

# Helper to create model gallery data

def create_gallery_data():
    gallery_items = []
    for model_id, img_path in MODEL_LIST:
        if os.path.exists(img_path):
            gallery_items.append((img_path, model_id.split("/")[-1]))
        else:
            placeholder = Image.new("RGB", (300, 300), color=(100, 100, 100))
            gallery_items.append((placeholder, model_id.split("/")[-1]))
    return gallery_items

with gr.Blocks(css=css, theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        f"""
        ## 🖌️ NSFW Uncensored Text & Imagery: AI Limits Explorer  
        {author_note}
        """,
        elem_classes=["title"],
    )

    # State variables
    current_seed = gr.State(0)
    selected_model_index = gr.State(None)

    # Model selection section
    with gr.Group(elem_id="model-selector-container"):
        gr.Markdown("### 🎨 Select a Model")
        model_gallery = gr.Gallery(
            value=create_gallery_data(),
            label="Available Models",
            show_label=False,
            columns=1,
            rows=1,
            height="300px",
            object_fit="cover",
            preview=False,
        )
        selected_model_display = gr.Markdown("No model selected", elem_id="selected-model-display")

    # Prompt controls
    with gr.Row():
        prompt = gr.Text(
            label="Prompt",
            elem_id="prompt-box",
            max_lines=3,
            placeholder="Enter your prompt in any language",
        )
        run_button = gr.Button("Generate", scale=0)

    # Output gallery – will display the generated image
    output_gallery = gr.Gallery(
        label="Generated Image",
        show_label=True,
        columns=1,
        height="auto",
        object_fit="contain",
    )
    status_text = gr.Textbox(label="Status", interactive=False)

    # Advanced settings accordion (kept minimal for clarity)
    with gr.Accordion("Advanced Settings", open=False):
        negative_prompt = gr.Text(
            label="Negative prompt",
            max_lines=1,
            value="nsfw, (low quality:1.2)",
        )
        seed = gr.Slider(label="Seed", minimum=0, maximum=MAX_SEED, step=1, value=0)
        randomize_seed = gr.Checkbox(label="Randomize seed", value=True)
        width = gr.Slider(label="Width", minimum=256, maximum=MAX_IMAGE_SIZE, step=32, value=1024)
        height = gr.Slider(label="Height", minimum=256, maximum=MAX_IMAGE_SIZE, step=32, value=1024)
        guidance_scale = gr.Slider(label="Guidance scale", minimum=0.0, maximum=20.0, step=0.1, value=7.0)
        num_inference_steps = gr.Slider(label="Inference steps", minimum=1, maximum=28, step=1, value=28)

    # Functions for UI interaction
    def select_model(evt: gr.SelectData, gallery_data):
        idx = evt.index
        model_name = MODEL_LIST[idx][0]
        return idx, f"Selected Model: {model_name}"

    model_gallery.select(
        fn=select_model,
        inputs=[model_gallery],
        outputs=[selected_model_index, selected_model_display],
    )

    run_button.click(
        fn=infer,
        inputs=[
            prompt,
            negative_prompt,
            seed,
            randomize_seed,
            width,
            height,
            guidance_scale,
            num_inference_steps,
            selected_model_index,
        ],
        outputs=[output_gallery, current_seed, status_text],
    )

demo.queue().launch()

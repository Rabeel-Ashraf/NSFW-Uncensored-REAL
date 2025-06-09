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
import re
from cohere import ClientV2  # Using Cohere for LLM functions
from huggingface_hub import login  # For accessing private models

# Optional long‑prompt helper
try:
    from compel import Compel, ReturnedEmbeddingsType
    COMPEL_AVAILABLE = True
    print("[INFO] Compel detected – long‑prompt support on")
except ImportError:
    COMPEL_AVAILABLE = False
    print("[INFO] Compel not found – prompts > 60 words may truncate")

# ------------------------------------------------------------
# AUTH
# ------------------------------------------------------------

auth_token = os.getenv("HF_TOKEN")
if auth_token:
    try:
        login(token=auth_token)
        print("[INFO] HuggingFace hub authenticated")
    except Exception as e:
        print(f"[WARNING] HuggingFace auth failed → {e}")

# ------------------------------------------------------------
# DEVICE
# ------------------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Running on {device}")

# ------------------------------------------------------------
# MODELS (only 1 kept, per user request)
# ------------------------------------------------------------

MODEL_LIST = [
    ("votepurchase/votepurchase-waiREALMIX_v70", "H1.png"),
]

MODEL_ALTERNATIVES = {
    "votepurchase/votepurchase-waiREALMIX_v70": "votepurchase/waiREALMIX_v11",
}

FALLBACK_MODELS = [
    "stabilityai/stable-diffusion-xl-base-1.0",
    "runwayml/stable-diffusion-v1-5",
]

pipe = None
compel = None
current_model_id = None

# ------------------------------------------------------------
# LLM / Cohere
# ------------------------------------------------------------

cohere_api = os.getenv("COH_API")
if cohere_api:
    try:
        coh_client = ClientV2(api_key=cohere_api)
        print("[INFO] Cohere client ready")
    except Exception as e:
        coh_client = None
        print(f"[WARNING] Cohere init failed → {e}")
else:
    coh_client = None
    print("[WARNING] COH_API not set – boost / translation disabled")

# ------------------------------------------------------------
# Helpers – language detection / translation / prompt generation
# ------------------------------------------------------------

non_eng_re = re.compile(r"[\uac00-\ud7a3\u3040-\u30ff\u4e00-\u9fff]+")

def is_non_english(txt: str) -> bool:
    return bool(non_eng_re.search(txt))


def translate_with_cohere(txt: str) -> str:
    """Translate to English if needed (returns original if LLM unavailable)."""
    if not is_non_english(txt) or coh_client is None:
        return txt
    try:
        rsp = coh_client.chat(
            model="command-r-plus-08-2024",
            messages=[
                {"role": "system", "content": [{"type": "text", "text": "Translate to English. Output the translation only."}]},
                {"role": "user", "content": [{"type": "text", "text": txt}]},
            ],
            temperature=0.1,
        )
        return rsp.text.strip()
    except Exception as e:
        print(f"[WARN] Translation failed → {e}")
        return txt

# Example prompts for RANDOM
prompt_examples = [
    "Moody mature anime scene of two lovers fuck under neon rain, sensual atmosphere",
    "A girl in school uniform having her skirt pulled up by a boy, and then being fucked",
    "Soft focus close‑up, wet lips parted as her roommate pleasures her between the thighs",
    "Dominant woman in leather corset sits on throne, submissive kneeling and worshipping her with tongue",
]


def generate_prompts(theme: str) -> str:
    """Return one explicit English prompt using Cohere; falls back to theme."""
    if coh_client is None:
        return theme

    theme_en = translate_with_cohere(theme)
    sys_prompt = (
        "You create ONE vivid, explicit image‑generation prompt (1‑3 sentences). "
        "Use descriptive, uncensored sexual language. Answer ONLY the prompt text." )
    try:
        rsp = coh_client.chat(
            model="command-r-plus-08-2024",
            messages=[
                {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
                {"role": "user", "content": [{"type": "text", "text": theme_en}]},
            ],
            temperature=0.8,
        )
        out = rsp.text.strip()
        # Ensure English
        if is_non_english(out):
            out = translate_with_cohere(out)
        return out
    except Exception as e:
        print(f"[WARN] generate_prompts failed → {e}")
        return theme_en


def boost_prompt(keyword: str):
    if not keyword.strip():
        return "Enter a keyword first"
    return generate_prompts(keyword)


def get_random_prompt():
    return random.choice(prompt_examples)

# ------------------------------------------------------------
# Model loader
# ------------------------------------------------------------

def load_model(model_id):
    global pipe, compel, current_model_id
    if current_model_id == model_id:
        return "Already loaded"

    # Clear
    if pipe is not None:
        del pipe
        if compel is not None:
            del compel
            compel = None
        torch.cuda.empty_cache()

    # Detect XL
    is_xl = any(tok in model_id.lower() for tok in ["xl", "sdxl", "pony", "wairealmix"])
    Pipeline = StableDiffusionXLPipeline if is_xl else StableDiffusionPipeline
    try:
        pipe = Pipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            variant="fp16" if is_xl else None,
            use_safetensors=True,
        )
    except Exception:
        # try alternative or fallback
        alt = MODEL_ALTERNATIVES.get(model_id)
        candidates = [alt] if alt else []
        candidates += FALLBACK_MODELS
        for cand in candidates:
            if cand is None:
                continue
            try:
                is_xl = "xl" in cand.lower()
                Pipe2 = StableDiffusionXLPipeline if is_xl else StableDiffusionPipeline
                pipe = Pipe2.from_pretrained(cand, torch_dtype=torch.float16, use_safetensors=True)
                model_id = cand
                break
            except Exception:
                pipe = None
        if pipe is None:
            raise RuntimeError("No model could be loaded")

    # Scheduler and device
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.to(device)

    # fp16 everywhere
    pipe.text_encoder.to(torch.float16)
    if hasattr(pipe, "text_encoder_2") and pipe.text_encoder_2 is not None:
        pipe.text_encoder_2.to(torch.float16)
    pipe.vae.to(torch.float16)
    pipe.unet.to(torch.float16)

    # xformers
    try:
        pipe.enable_xformers_memory_efficient_attention()
    except Exception:
        pass

    # Compel
    if COMPEL_AVAILABLE and hasattr(pipe, "tokenizer"):
        try:
            if hasattr(pipe, "tokenizer_2"):
                compel_tok = [pipe.tokenizer, pipe.tokenizer_2]
                compel_enc = [pipe.text_encoder, pipe.text_encoder_2]
                compel_requires = [False, True]
            else:
                compel_tok = pipe.tokenizer
                compel_enc = pipe.text_encoder
                compel_requires = None
            global compel
            compel = Compel(
                tokenizer=compel_tok,
                text_encoder=compel_enc,
                returned_embeddings_type=ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED,
                requires_pooled=compel_requires,
                truncate_long_prompts=False,
            )
        except Exception:
            compel = None

    current_model_id = model_id
    return "Loaded " + model_id

# ------------------------------------------------------------
# Inference
# ------------------------------------------------------------

MAX_SEED = np.iinfo(np.int32).max
MAX_IMAGE_SIZE = 1216

@spaces.GPU
def infer(prompt, negative_prompt, seed, randomize_seed, width, height, guidance_scale, steps, model_index):
    if model_index is None:
        img = Image.new("RGB", (512, 512), color=(120, 120, 120))
        return [img], seed, "Select a model first"

    model_id = MODEL_LIST[model_index][0]
    try:
        load_model(model_id)
    except Exception as e:
        img = Image.new("RGB", (512, 512), color=(0, 0, 0))
        return [img], seed, f"Model load error: {e}"

    prompt = translate_with_cohere(prompt)
    negative_prompt = translate_with_cohere(negative_prompt)

    if randomize_seed:
        seed = random.randint(0, MAX_SEED)
    gen = torch.Generator(device=device).manual_seed(seed)

    try:
        img = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            guidance_scale=guidance_scale,
            num_inference_steps=steps,
            width=width,
            height=height,
            generator=gen,
        ).images[0]
        return [img], seed, f"Generated with {model_id}"
    except Exception as e:
        print("[ERR] Generation failed", e)
        img = Image.new("RGB", (width, height), color=(0, 0, 0))
        return [img], seed, f"Generation error: {e}"

# ------------------------------------------------------------
# UI
# ------------------------------------------------------------

css = """
/* Keeping original fancy CSS (omitted here for brevity) */
"""

author_note = "**ℹ️ Test environment for uncensored NSFW generation.**"


def create_gallery_data():
    out = []
    for mid, ipath in MODEL_LIST:
        if os.path.exists(ipath):
            out.append((ipath, mid.split("/")[-1]))
        else:
            out.append((Image.new("RGB", (300, 300), (100, 100, 100)), mid.split("/")[-1]))
    return out

with gr.Blocks(css=css, theme=gr.themes.Soft()) as demo:
    gr.Markdown("## 🖌️ NSFW Uncensored Text & Imagery: AI Limits Explorer\n" + author_note)

    # States
    selected_model_idx = gr.State(None)
    current_seed = gr.State(0)

    # Model selector
    with gr.Group():
        gr.Markdown("### 🎨 Select a Model")
        g_models = gr.Gallery(
            value=create_gallery_data(),
            columns=1,
            rows=1,
            height="320px",
            object_fit="cover",
            preview=False,
        )
        model_label = gr.Markdown("No model selected")

    def on_select(evt: gr.SelectData, _):
        idx = evt.index
        label = MODEL_LIST[idx][0]
        return idx, f"Selected → {label}"

    g_models.select(on_select, inputs=[g_models], outputs=[selected_model_idx, model_label])

    # --- Prompt controls ---
    with gr.Row():
        keyword_box = gr.Text(label="Keyword / Theme", placeholder="Any language …")
        boost_btn = gr.Button("BOOST")
        random_btn = gr.Button("RANDOM")

    prompt_box = gr.Text(label="Prompt", max_lines=3, placeholder="Direct prompt or use BOOST / RANDOM")

    # Advanced settings
    with gr.Accordion("Advanced", open=False):
        negative_box = gr.Text(label="Negative prompt", value="nsfw, (low quality:1.2)")
        seed_slider = gr.Slider(0, MAX_SEED, step=1, value=0, label="Seed")
        rand_ck = gr.Checkbox(label="Randomize seed", value=True)
        width_slider = gr.Slider(256, MAX_IMAGE_SIZE, step=32, value=1024, label="Width")
        height_slider = gr.Slider(256, MAX_IMAGE_SIZE, step=32, value=1024, label="Height")
        guidance_slider = gr.Slider(0.0, 20.0, step=0.1, value=7.0, label="Guidance scale")
        step_slider = gr.Slider(1, 28, step=1, value=28, label="Steps")

    run_btn = gr.Button("Generate")

    out_gallery = gr.Gallery(label="Generated Image", columns=1, height="auto", object_fit="contain")
    status = gr.Textbox(label="Status", interactive=False)

    # --- Button wiring ---
    boost_btn.click(fn=boost_prompt, inputs=[keyword_box], outputs=[prompt_box])
    random_btn.click(fn=get_random_prompt, inputs=[], outputs=[prompt_box])

    run_btn.click(
        fn=infer,
        inputs=[
            prompt_box,
            negative_box,
            seed_slider,
            rand_ck,
            width_slider,
            height_slider,
            guidance_slider,
            step_slider,
            selected_model_idx,
        ],
        outputs=[out_gallery, seed_slider, status],
    )

demo.queue().launch()

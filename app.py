# ------------------------------------------------------------
# REQUIRED PACKAGES:
#   pip install spaces gradio numpy pillow diffusers transformers torch cohere huggingface_hub
#   Optional: pip install compel (for long‑prompt support)
# ------------------------------------------------------------

import os
import spaces
import gradio as gr
import numpy as np
from PIL import Image
import random
import re
import torch
from diffusers import (
    StableDiffusionXLPipeline,
    StableDiffusionPipeline,
    EulerAncestralDiscreteScheduler,
)
from cohere import ClientV2  # LLM (translation & prompt boost)
from huggingface_hub import login

# ------------------------------------------------------------
# OPTIONAL LONG‑PROMPT HELPER (Compel)
# ------------------------------------------------------------
try:
    from compel import Compel, ReturnedEmbeddingsType

    COMPEL_AVAILABLE = True
    print("[INFO] Compel detected – long‑prompt support enabled")
except ImportError:
    COMPEL_AVAILABLE = False
    print("[INFO] Compel not installed – prompts > 60 words may truncate")

# ------------------------------------------------------------
# AUTHENTICATION (HF TOKEN)
# ------------------------------------------------------------

auth_token = os.getenv("HF_TOKEN")
if auth_token:
    try:
        login(token=auth_token)
        print("[INFO] HuggingFace Hub authenticated")
    except Exception as e:
        print(f"[WARN] HuggingFace auth failed → {e}")

# ------------------------------------------------------------
# DEVICE
# ------------------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Using device: {device}")

# ------------------------------------------------------------
# MODEL CONFIG – single model kept per user request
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
# COHERE LLM (for translation & boost)
# ------------------------------------------------------------

cohere_api = os.getenv("COH_API")
if cohere_api:
    try:
        coh_client = ClientV2(api_key=cohere_api)
        print("[INFO] Cohere client ready")
    except Exception as e:
        coh_client = None
        print(f"[WARN] Cohere init failed → {e}")
else:
    coh_client = None
    print("[WARN] COH_API not set – BOOST / translation disabled")

# ------------------------------------------------------------
# LANGUAGE & PROMPT HELPERS
# ------------------------------------------------------------

non_eng_re = re.compile(r"[\uac00-\ud7a3\u3040-\u30ff\u4e00-\u9fff]+")

def is_non_english(text: str) -> bool:
    return bool(non_eng_re.search(text))


def translate_with_cohere(text: str) -> str:
    """Translate to English if needed. Returns original on failure."""
    if not is_non_english(text) or coh_client is None:
        return text
    try:
        rsp = coh_client.chat(
            model="command-r-plus-08-2024",
            messages=[
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "Translate to English. Output translation only."}],
                },
                {"role": "user", "content": [{"type": "text", "text": text}]},
            ],
            temperature=0.1,
        )
        return rsp.text.strip()
    except Exception as e:
        print(f"[WARN] Translation failed → {e}")
        return text

# Example RANDOM prompts
prompt_examples = [
    "Moody mature anime scene of two lovers fuck under neon rain, sensual atmosphere",
    "A girl in school uniform having her skirt pulled up by a boy, and then being fucked",
    "Soft focus close‑up, wet lips parted as her roommate pleasures her between the thighs",
    "Dominant woman in leather corset sits on throne, submissive kneeling and worshipping her with tongue",
]


def generate_prompts(theme: str) -> str:
    """Return one explicit English prompt using Cohere; fall back gracefully."""
    if coh_client is None:
        return theme
    try:
        theme_en = translate_with_cohere(theme)
        sys_msg = "You create ONE vivid, explicit image‑generation prompt (1‑3 sentences). Use uncensored sexual language. Output ONLY the prompt."
        rsp = coh_client.chat(
            model="command-r-plus-08-2024",
            messages=[
                {"role": "system", "content": [{"type": "text", "text": sys_msg}]},
                {"role": "user", "content": [{"type": "text", "text": theme_en}]},
            ],
            temperature=0.8,
        )
        out = rsp.text.strip()
        if is_non_english(out):
            out = translate_with_cohere(out)
        return out
    except Exception as e:
        print(f"[WARN] generate_prompts failed → {e}")
        return translate_with_cohere(theme)


def boost_prompt(keyword: str):
    return "Enter a keyword first" if not keyword.strip() else generate_prompts(keyword)


def get_random_prompt():
    return random.choice(prompt_examples)

# ------------------------------------------------------------
# MODEL LOADER
# ------------------------------------------------------------

def load_model(model_id: str):
    global pipe, compel, current_model_id
    if current_model_id == model_id:
        return "Already loaded"

    # Clear previous
    if pipe is not None:
        del pipe
        if compel is not None:
            del compel
            compel = None
        torch.cuda.empty_cache()

    # Detect SDXL vs SD1.5
    is_xl = any(tok in model_id.lower() for tok in ["xl", "sdxl", "pony", "wairealmix"])
    Pipeline = StableDiffusionXLPipeline if is_xl else StableDiffusionPipeline

    # Attempt load
    try:
        pipe = Pipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            variant="fp16" if is_xl else None,
            use_safetensors=True,
        )
    except Exception:
        # alternative / fallback
        candidates = []
        alt = MODEL_ALTERNATIVES.get(model_id)
        if alt:
            candidates.append(alt)
        candidates += FALLBACK_MODELS
        for cand in candidates:
            try:
                is_xl = "xl" in cand.lower()
                Pipeline2 = StableDiffusionXLPipeline if is_xl else StableDiffusionPipeline
                pipe = Pipeline2.from_pretrained(cand, torch_dtype=torch.float16, use_safetensors=True)
                model_id = cand
                break
            except Exception:
                pipe = None
        if pipe is None:
            raise RuntimeError("No model could be loaded")

    # Scheduler & device
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.to(device)

    # fp16 casts
    pipe.text_encoder.to(torch.float16)
    if hasattr(pipe, "text_encoder_2") and pipe.text_encoder_2 is not None:
        pipe.text_encoder_2.to(torch.float16)
    pipe.vae.to(torch.float16)
    pipe.unet.to(torch.float16)

    # xformers (optional)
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
    return f"Loaded {model_id}"

# ------------------------------------------------------------
# INFERENCE
# ------------------------------------------------------------

MAX_SEED = np.iinfo(np.int32).max
MAX_IMAGE_SIZE = 1216

@spaces.GPU
def infer(prompt, negative_prompt, seed, randomize_seed, width, height, guidance_scale, steps, model_index):
    if model_index is None:
        img = Image.new("RGB", (512, 512), (120, 120, 120))
        return [img], seed, "Select a model first"

    model_id = MODEL_LIST[model_index][0]
    try:
        load_model(model_id)
    except Exception as e:
        img = Image.new("RGB", (512, 512), (0, 0, 0))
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
        img = Image.new("RGB", (width, height), (0, 0, 0))
        return [img], seed, f"Generation error: {e}"

# ------------------------------------------------------------
# UI (Gradio)
# ------------------------------------------------------------

css = """
/* Original CSS kept – omitted for brevity */
"""

author_note = "**ℹ️ Test environment for uncensored NSFW generation.**"


def create_gallery_data():
    items = []
    for mid, ipath in MODEL_LIST:
        if os.path.exists(ipath):
            items.append((ipath, mid.split("/")[-1]))
        else:
            items.append((Image.new("RGB", (300, 300), (100, 100, 100)), mid.split("/")[-1]))
    return items

with gr.Blocks(css=css, theme=gr.themes.Soft()) as demo:
    gr.Markdown(f"## 🖌️ NSFW Uncensored Text & Imagery: AI Limits Explorer  \n{author_note}")

    selected_model_idx = gr.State(None)
    current_seed_state = gr.State(0)

    # --- Model selector ---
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

    def on_model_select(evt: gr.SelectData, _):
        idx = evt.index
        return idx, f"Selected → {MODEL_LIST[idx][0]}"

    g_models.select(on_model_select, inputs=[g

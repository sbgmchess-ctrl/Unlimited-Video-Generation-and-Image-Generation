import gc
import os
import subprocess
import tempfile
import torch
import soundfile as sf
import gradio as gr
from diffusers import (
    DiffusionPipeline,
    AutoPipelineForText2Image,
    AudioLDM2Pipeline,
)
from diffusers.utils import export_to_video

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

# Curated open-weight models compatible with Hugging Face Diffusers on a 15GB T4 GPU
VIDEO_MODELS = {
    "Wan 2.2 TI2V-5B (Fast Video)": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
    "Wan 2.1 T2V-1.3B (Ultra-Light Video)": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
    "LTX-Video 0.9.7 (Fast Cinematic Video)": "Lightricks/LTX-Video-0.9.7-distilled",
    "CogVideoX-5B (High Detail Video)": "THUDM/CogVideoX-5b",
}

IMAGE_MODELS = {
    "FLUX.1 Schnell (Fast Photorealistic)": "black-forest-labs/FLUX.1-schnell",
    "Stable Diffusion XL Base 1.0": "stabilityai/stable-diffusion-xl-base-1.0",
    "Stable Diffusion 3.5 Medium": "stabilityai/stable-diffusion-3.5-medium",
}

AUDIO_MODEL_ID = "cvssp/audioldm2-music"

current_pipe = None
current_model_id = None


def clear_vram():
    global current_pipe, current_model_id
    if current_pipe is not None:
        del current_pipe
        current_pipe = None
        current_model_id = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_pipeline(model_id, task_type):
    global current_pipe, current_model_id
    if current_model_id == model_id and current_pipe is not None:
        return current_pipe

    clear_vram()

    if task_type == "image":
        pipe = AutoPipelineForText2Image.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        )
    elif task_type == "video":
        pipe = DiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        )
    elif task_type == "audio":
        pipe = AudioLDM2Pipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
        )

    pipe.enable_model_cpu_offload()
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()

    current_pipe = pipe
    current_model_id = model_id
    return pipe


def generate_image(model_label, prompt, negative_prompt, width, height, steps, guidance, seed):
    model_id = IMAGE_MODELS[model_label]
    pipe = load_pipeline(model_id, "image")

    generator = None
    if seed >= 0:
        generator = torch.Generator("cpu").manual_seed(int(seed))

    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt if negative_prompt.strip() else None,
        width=int(width),
        height=int(height),
        num_inference_steps=int(steps),
        guidance_scale=float(guidance),
        generator=generator,
    )
    out_path = tempfile.NamedTemporaryFile(suffix=".png", delete=False).name
    result.images[0].save(out_path)
    return out_path


def generate_video_with_audio(
    model_label,
    prompt,
    negative_prompt,
    num_frames,
    steps,
    guidance,
    seed,
    enable_audio,
    audio_prompt,
):
    model_id = VIDEO_MODELS[model_label]
    pipe = load_pipeline(model_id, "video")

    generator = None
    if seed >= 0:
        generator = torch.Generator("cpu").manual_seed(int(seed))

    kwargs = {
        "prompt": prompt,
        "num_frames": int(num_frames),
        "num_inference_steps": int(steps),
        "guidance_scale": float(guidance),
        "generator": generator,
    }
    if negative_prompt.strip():
        kwargs["negative_prompt"] = negative_prompt

    frames = pipe(**kwargs).frames[0]
    raw_video_path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    export_to_video(frames, raw_video_path, fps=16)

    if not enable_audio:
        return raw_video_path

    # Generate synchronized soundtrack / SFX and mux into the MP4
    duration_sec = max(2.0, round(int(num_frames) / 16.0, 1))
    sfx_text = audio_prompt.strip() if audio_prompt.strip() else prompt
    audio_pipe = load_pipeline(AUDIO_MODEL_ID, "audio")
    audio_wave = audio_pipe(
        sfx_text,
        num_inference_steps=40,
        audio_length_in_s=duration_sec,
    ).audios[0]

    wav_path = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    sf.write(wav_path, audio_wave, samplerate=16000)

    final_video_path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            raw_video_path,
            "-i",
            wav_path,
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            final_video_path,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return final_video_path


with gr.Blocks(title="AI Video & Image Studio") as demo:
    gr.Markdown("# AI Video, Audio & Image Generation Studio")

    with gr.Tabs():
        with gr.Tab("Video + Audio Generation"):
            with gr.Row():
                with gr.Column():
                    vid_model = gr.Dropdown(
                        choices=list(VIDEO_MODELS.keys()),
                        value="Wan 2.2 TI2V-5B (Fast Video)",
                        label="Video Model",
                    )
                    vid_prompt = gr.Textbox(
                        label="Video Prompt",
                        placeholder="A cinematic drone shot of ocean waves crashing onto black sand cliffs at sunset",
                        lines=3,
                    )
                    vid_neg = gr.Textbox(
                        label="Negative Prompt (Optional)",
                        value="blurry, low quality, distorted, watermark",
                    )
                    enable_audio = gr.Checkbox(
                        label="Auto-Generate Synchronized Audio Track",
                        value=True,
                    )
                    audio_prompt = gr.Textbox(
                        label="Audio / Sound Effects Prompt (Leave blank to match video prompt)",
                        placeholder="Loud ocean waves crashing, seagulls, gentle coastal wind",
                    )
                    with gr.Row():
                        vid_frames = gr.Slider(17, 81, value=33, step=8, label="Frames (16 FPS)")
                        vid_steps = gr.Slider(10, 50, value=25, step=1, label="Steps")
                    with gr.Row():
                        vid_guidance = gr.Slider(1.0, 12.0, value=5.0, step=0.5, label="Guidance Scale")
                        vid_seed = gr.Number(value=-1, label="Seed (-1 = Random)")
                    vid_btn = gr.Button("Generate Video + Audio", variant="primary")
                with gr.Column():
                    vid_out = gr.Video(label="Generated Video")

            vid_btn.click(
                fn=generate_video_with_audio,
                inputs=[
                    vid_model,
                    vid_prompt,
                    vid_neg,
                    vid_frames,
                    vid_steps,
                    vid_guidance,
                    vid_seed,
                    enable_audio,
                    audio_prompt,
                ],
                outputs=vid_out,
            )

        with gr.Tab("Image Generation"):
            with gr.Row():
                with gr.Column():
                    img_model = gr.Dropdown(
                        choices=list(IMAGE_MODELS.keys()),
                        value="FLUX.1 Schnell (Fast Photorealistic)",
                        label="Image Model",
                    )
                    img_prompt = gr.Textbox(
                        label="Image Prompt",
                        placeholder="Ultra-detailed studio portrait of an astronaut in a neon-lit cybernetic greenhouse",
                        lines=3,
                    )
                    img_neg = gr.Textbox(
                        label="Negative Prompt (Optional)",
                        value="blurry, deformed, low resolution",
                    )
                    with gr.Row():
                        img_w = gr.Slider(512, 1344, value=1024, step=64, label="Width")
                        img_h = gr.Slider(512, 1344, value=1024, step=64, label="Height")
                    with gr.Row():
                        img_steps = gr.Slider(1, 50, value=4, step=1, label="Steps (Use 4 for FLUX Schnell)")
                        img_guidance = gr.Slider(0.0, 12.0, value=0.0, step=0.5, label="Guidance (0 for Schnell)")
                    img_seed = gr.Number(value=-1, label="Seed (-1 = Random)")
                    img_btn = gr.Button("Generate Image", variant="primary")
                with gr.Column():
                    img_out = gr.Image(label="Generated Image", type="filepath")

            img_btn.click(
                fn=generate_image,
                inputs=[
                    img_model,
                    img_prompt,
                    img_neg,
                    img_w,
                    img_h,
                    img_steps,
                    img_guidance,
                    img_seed,
                ],
                outputs=img_out,
            )

if __name__ == "__main__":
    demo.launch(share=True)

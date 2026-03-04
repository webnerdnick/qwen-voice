import os
from datetime import datetime
import numpy as np
import torch
import gradio as gr
import soundfile as sf
from qwen_tts import Qwen3TTSModel

MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
CUSTOM_VOICE_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GEN_DIR = os.path.join(BASE_DIR, "generated_audio")
os.makedirs(GEN_DIR, exist_ok=True)

_model = None
_custom_model = None
device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32


def load_model():
    global _model
    if _model is None:
        _model = Qwen3TTSModel.from_pretrained(
            MODEL_ID,
            device_map=device,
            dtype=torch_dtype,
            low_cpu_mem_usage=True,
        )
    return _model


def load_custom_voice_model():
    global _custom_model
    if _custom_model is None:
        _custom_model = Qwen3TTSModel.from_pretrained(
            CUSTOM_VOICE_MODEL_ID,
            device_map=device,
            dtype=torch_dtype,
            low_cpu_mem_usage=True,
        )
    return _custom_model


def generate_voice_clone(ref_audio_path, ref_text, target_text, language):
    if not ref_audio_path:
        return None, "Please provide a reference audio file."
    if not ref_text:
        return None, "Please provide reference text that matches the reference audio." 
    if not target_text:
        return None, "Please provide target text to synthesize."

    model = load_model()
    wavs, sr = model.generate_voice_clone(
        text=target_text,
        language=language,
        ref_audio=ref_audio_path,
        ref_text=ref_text,
    )
    audio = np.array(wavs[0], dtype=np.float32)
    audio = np.clip(audio, -1.0, 1.0)
    audio_int16 = (audio * 32767).astype(np.int16)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(GEN_DIR, f"output_{ts}.wav")
    sf.write(out_path, audio_int16, sr, subtype="PCM_16")

    return (sr, audio_int16), f"Saved to {out_path}"


def generate_predefined_speaker(text, speaker, style_text, language):
    if not text:
        return None, "Please provide text to synthesize."
    if not speaker:
        return None, "Please select a speaker."

    model = load_custom_voice_model()
    kwargs = {
        "text": text,
        "language": language,
        "speaker": speaker.lower(),
    }
    if style_text:
        kwargs["instruct"] = style_text

    wavs, sr = model.generate_custom_voice(**kwargs)
    audio = np.array(wavs[0], dtype=np.float32)
    audio = np.clip(audio, -1.0, 1.0)
    audio_int16 = (audio * 32767).astype(np.int16)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(GEN_DIR, f"custom_{speaker}_{ts}.wav")
    sf.write(out_path, audio_int16, sr, subtype="PCM_16")

    return (sr, audio_int16), f"Saved to {out_path}"


def build_ui():
    with gr.Blocks(title="Qwen3 TTS") as demo:
        gr.Markdown("""
        ## Qwen3-TTS
        Voice clone with your own reference, plus predefined speakers with optional style.
        """)

        with gr.Tabs():
            with gr.Tab("Voice Clone"):
                with gr.Row():
                    ref_audio = gr.Audio(
                        label="Reference Audio (upload or record)",
                        sources=["upload", "microphone"],
                        type="filepath",
                    )
                    language = gr.Dropdown(
                        label="Language",
                        choices=["English", "Chinese"],
                        value="English",
                    )

                ref_text = gr.Textbox(
                    label="Reference Text (matches the reference audio)",
                    lines=3,
                    placeholder="Enter the transcript of the reference audio",
                )

                target_text = gr.Textbox(
                    label="Target Text (what to synthesize)",
                    lines=3,
                    placeholder="Enter the text to generate with cloned voice",
                )

                generate_btn = gr.Button("Generate", variant="primary")
                status = gr.Markdown("Model: {} | Device: {} | Dtype: {}".format(MODEL_ID, device, torch_dtype))
                output_audio = gr.Audio(label="Output", type="numpy")
                output_msg = gr.Textbox(label="Status", interactive=False)

                generate_btn.click(
                    fn=generate_voice_clone,
                    inputs=[ref_audio, ref_text, target_text, language],
                    outputs=[output_audio, output_msg],
                )

            with gr.Tab("Predefined Speakers"):
                tts_text = gr.Textbox(
                    label="Text to synthesize",
                    lines=3,
                    placeholder="Enter the text you want to convert to speech",
                )
                tts_speaker = gr.Dropdown(
                    label="Speaker",
                    choices=["Ryan", "Aiden"],
                    value="Ryan",
                )
                tts_style = gr.Textbox(
                    label="Style instruction (optional)",
                    lines=2,
                    placeholder="e.g., Warm and friendly, slightly excited",
                )
                tts_language = gr.Dropdown(
                    label="Language",
                    choices=["English", "Chinese"],
                    value="English",
                )
                tts_btn = gr.Button("Generate Speech", variant="primary")
                tts_audio_out = gr.Audio(label="Output", type="numpy")
                tts_status = gr.Textbox(label="Status", interactive=False)

                tts_btn.click(
                    fn=generate_predefined_speaker,
                    inputs=[tts_text, tts_speaker, tts_style, tts_language],
                    outputs=[tts_audio_out, tts_status],
                )

    return demo


def main():
    demo = build_ui()
    # queue to allow concurrent requests; adjust max_size if needed
    demo.queue(max_size=2).launch()


if __name__ == "__main__":
    main()

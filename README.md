# Qwen3-TTS Local Demo

Web UI for two modes:
- Voice Clone: provide reference audio + transcript to clone a voice.
- Predefined Speakers: synthesize with preset speakers (Ryan, Aiden) plus optional style text.

## Prerequisites
- Python 3.10+ (3.11/3.12 recommended)
- Windows (commands below use PowerShell) or another OS with equivalent commands
- Enough disk/RAM to load the 1.7B models (CPU is supported but slower).

## Setup
If you do not already have a virtual environment:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:
```powershell
pip install --upgrade pip
pip install qwen-tts gradio torch soundfile
```
> Torch will pick CPU by default if no CUDA GPU is available. If you have a GPU, install the CUDA build of torch that matches your drivers.

## Run the app
```powershell
python app.py
```
Then open the local URL printed by Gradio (e.g., http://127.0.0.1:7860).

## Using the UI
- **Voice Clone tab**: upload/record reference audio, enter its transcript, pick language, and enter target text. Generates cloned speech and saves WAV files under generated_audio.
- **Predefined Speakers tab**: enter text, choose speaker (Ryan or Aiden), optional style instruction, pick language, and generate. Outputs also save under generated_audio with timestamped filenames.

## Notes
- Models download on first run (Base and CustomVoice checkpoints), so the first launch may take time and network bandwidth.
- Outputs are written as 16-bit PCM WAVs in generated_audio/.
- If you encounter dtype/device issues, app auto-selects CPU/GPU and dtype; ensure your torch install matches your hardware.

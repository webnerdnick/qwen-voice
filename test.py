import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel

# Choose device/dtype that work without FlashAttention/GPU.
device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

model = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    device_map=device,
    dtype=torch_dtype,
)

ref_audio = "audio.mp3"
ref_text  = "As we think of the wonderful love of God for us one of the main reasons reasons we struggle with fully comprehending it after we're saved and after God works in our hearts is the fact that we live in a world who is controlled by the one who does not want us to know the Lord."

wavs, sr = model.generate_voice_clone(
    text="Thank you for calling Hope Baptist Church. If you know the extension of the person you wish to reach, please enter it now, otherwise choose from the following options.  For service times, please press 1.",
    language="English",
    ref_audio=ref_audio,
    ref_text=ref_text,
)
sf.write("output_voice_clone.wav", wavs[0], sr)
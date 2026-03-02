import whisper
from whisper.model import AudioEncoder
from infer_vsr_avsr import cogenav_forward
from models.cogenav import CoGenAV
import torch 
import decord
import evaluate
import librosa
import omegaconf

file_path = "C:\\ReBel\\github\\HackSussex2026\\stimuli\\word_stimulus_video\\mcgurk\\nail\\a.mp4"
video = load_video(file_path, num_frames = 30).half().cuda() #i put frame rate in not total frames
audio = load_audio(file_path).half().cuda()
options = whisper.DecodingOptions(language="en", fp16=False)

# Override the Whisper encoder's forward function
AudioEncoder.forward = cogenav_forward
# Load CoGenAV model
cogenav = CoGenAV(cfg_file="config/base.yaml", model_tensor="weights/base_cogenav.pt")
# Load Whisper model as SR_Head
SR_Head = whisper.load_model("small", download_root="weights/whisper/")
SR_Head.encoder.adapter = cogenav.adapter.half()
# Prepare input using CoGenAV
input_ids = cogenav(video, audio).permute(0, 2, 1)  # For cogenav_av
# input_ids = cogenav(video, None).permute(0, 2, 1)  # For cogenav_v
# input_ids = cogenav(None, audio).permute(0, 2, 1)  # For cogenav_a
# input_ids = audio  # For whisper_a
# Decode using Whisper model
result = whisper.decode(SR_Head, input_ids, options)[0]

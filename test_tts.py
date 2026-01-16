# import gTTS # process fail
from gtts import gTTS
import librosa
import numpy as np
import os

print("Testing gTTS...")
try:
    tts = gTTS("Hello testing", lang='en', tld='co.in')
    tts.save("test.mp3")
    print("MP3 saved.")
except Exception as e:
    print(f"gTTS failed: {e}")
    exit(1)

print("Testing Librosa Load...")
try:
    # Try loading with default backend (should be soundfile)
    audio, sr = librosa.load("test.mp3", sr=16000)
    print(f"Loaded audio! Shape: {audio.shape}, SR: {sr}")
    print("Success!")
except Exception as e:
    print(f"Librosa failed: {e}")
    # Try soundfile directly
    try:
        import soundfile as sf
        data, samplerate = sf.read('test.mp3')
        print(f"Soundfile direct read success. SR: {samplerate}")
    except Exception as e2:
        print(f"Soundfile failed too: {e2}")

if os.path.exists("test.mp3"):
    try:
        os.remove("test.mp3")
    except:
        pass


import pyaudio
import numpy as np
import torch
import Levenshtein
from colorama import Fore, Style, init
import sys
import collections
import time
import math
import os
from gtts import gTTS
import librosa

# Initialize Colorama
init()

# --- Configuration ---
MODEL_NAME = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
SAMPLE_RATE = 16000
CHUNK_SIZE = 1024
FORMAT = pyaudio.paFloat32
CHANNELS = 1

# VAD / Auto-Stop Settings
SILENCE_THRESHOLD_RMS = 0.005  # RMS Float32. Adjust if too sensitive/insensitive.
SILENCE_DURATION_S = 1.5       # Stop after 1.5 seconds of silence
MIN_RECORD_SECONDS = 0.5       # Minimum recording time to avoid instant stops

# --- Helper Functions ---

def get_target_phonemes(text, processor, model):
    """
    Generate target phonemes by synthesizing speech in Indian English (gTTS)
    and feeding it through the same model.
    """
    if not text:
        return ""
    
    print(Fore.CYAN + "   (Generating target via Indian English TTS...)" + Style.RESET_ALL)
    
    filename = "temp_target.mp3"
    try:
        # 1. Generate Audio (Indian English)
        tts = gTTS(text, lang='en', tld='co.in')
        tts.save(filename)
        
        # 2. Load Audio
        # librosa loads as float32, mono, and resamples to 16000 automatically
        audio_input, _ = librosa.load(filename, sr=16000)
        
        # 3. Predict Phonemes
        input_values = torch.tensor(audio_input).unsqueeze(0)
        with torch.no_grad():
            logits = model(input_values).logits
        
        predicted_ids = torch.argmax(logits, dim=-1)
        transcription = processor.batch_decode(predicted_ids)[0]
        
        return transcription
        
    except Exception as e:
        print(Fore.RED + f"Error generating target: {e}" + Style.RESET_ALL)
        # Fallback? No, just return empty or error
        return ""
    finally:
        if os.path.exists(filename):
            try:
                os.remove(filename)
            except:
                pass

def calculate_rms(audio_chunk):
    """Calculate Root Mean Square (volume) of a chunk of float32 samples."""
    # audio_chunk is numpy array of float32
    return np.sqrt(np.mean(audio_chunk**2))

def print_diff(target, source):
    """
    Print a colored diff between target and source phonemes.
    Green = Correct, Red = Wrong/Extra, Yellow = Missing
    """
    # editops returns (op, src_idx, dest_idx) # Note: source=target, dest=actual output in Levenshtein logic usually
    # But let's stick to Levenshtein.editops(source_string, destination_string)
    # We want to transform TARGET (correct) -> SOURCE (user input) to see errors relative to target.
    
    # target: clean phonemes (e.g. "k æ t")
    # source: user input (e.g. "k æ d")
    
    # Pre-process: remove spaces for char-by-char comparison if they are single chars, 
    # but IPA symbols can be multi-char. 
    # For simplicity, we assume generic IPA symbols are space-separated or single chars.
    # eng_to_ipa output is usually space separated? Actually usually no spaces "kæt".
    # Allosaurus/Wav2Vec2 output is "k æ t" or "kæt".
    # Let's normalize by removing spaces for comparison.
    
    t_clean = target.replace(" ", "")
    s_clean = source.replace(" ", "")
    
    ops = Levenshtein.editops(t_clean, s_clean)
    
    # Reconstruct the display
    # We will build a "Result" string.
    
    output = []
    
    # Pointers
    t_idx = 0
    s_idx = 0
    
    for op, t_i, s_i in ops:
        # Before this op, everything was a match
        while t_idx < t_i:
            output.append(f"{Fore.GREEN}{t_clean[t_idx]}{Style.RESET_ALL}")
            t_idx += 1
            s_idx += 1 # Match consumes both
            
        if op == 'replace':
            # Substituted: User said s_clean[s_i] instead of t_clean[t_idx]
            output.append(f"{Fore.RED}{s_clean[s_i]}{Style.RESET_ALL}")
            t_idx += 1
            s_idx += 1
        elif op == 'insert':
            # Inserted: User said extra s_clean[s_i]
            output.append(f"{Fore.RED}{s_clean[s_i]}{Style.RESET_ALL}")
            s_idx += 1
        elif op == 'delete':
            # Deleted: User missed t_clean[t_idx]
            output.append(f"{Fore.YELLOW}_{t_clean[t_idx]}_{Style.RESET_ALL}")
            t_idx += 1
            
    # Append any remaining matches
    while t_idx < len(t_clean):
        output.append(f"{Fore.GREEN}{t_clean[t_idx]}{Style.RESET_ALL}")
        t_idx += 1
        
    # Append any remaining insertions (trailing garbage)
    while s_idx < len(s_clean):
         output.append(f"{Fore.RED}{s_clean[s_idx]}{Style.RESET_ALL}")
         s_idx += 1

    return "".join(output)

def main():
    print(Fore.CYAN + "Initializing System..." + Style.RESET_ALL)
    
    # Load Models
    try:
        # Workaround for Windows machines without espeak backend
        from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2Processor, Wav2Vec2ForCTC

        feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_NAME)
        tokenizer = Wav2Vec2CTCTokenizer.from_pretrained(MODEL_NAME)
        processor = Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)
        model = Wav2Vec2ForCTC.from_pretrained(MODEL_NAME)
    except Exception as e:
        print(Fore.RED + f"Error loading model: {e}" + Style.RESET_ALL)
        return

    print(Fore.GREEN + "Ready!" + Style.RESET_ALL)
    
    p = pyaudio.PyAudio()
    
    while True:
        try:
            print("\n" + "="*50)
            target_text = input(f"{Fore.CYAN}Enter target text (or Press Enter to Exit): {Style.RESET_ALL}").strip()
            if not target_text:
                print("Exiting.")
                break
                
            target_phonemes = get_target_phonemes(target_text, processor, model)
            print(f"Target:  {Fore.YELLOW}{target_phonemes}{Style.RESET_ALL}")
            
            input(f"{Fore.WHITE}Press {Fore.GREEN}[ENTER]{Fore.WHITE} and start speaking...{Style.RESET_ALL}")
            
            # Start Recording
            stream = p.open(format=FORMAT,
                            channels=CHANNELS,
                            rate=SAMPLE_RATE,
                            input=True,
                            frames_per_buffer=CHUNK_SIZE)
            
            print(f"{Fore.RED}● Listening... (Speak now){Style.RESET_ALL}")
            
            audio_buffer = []
            silence_start_time = None
            speaking_started = False
            start_time = time.time()
            
            while True:
                data_bytes = stream.read(CHUNK_SIZE, exception_on_overflow=False)
                audio_buffer.append(data_bytes)
                
                # Check for silence
                chunk_np = np.frombuffer(data_bytes, dtype=np.float32)
                rms = calculate_rms(chunk_np)
                
                current_time = time.time()
                
                if rms > SILENCE_THRESHOLD_RMS:
                    silence_start_time = None
                    if not speaking_started:
                        speaking_started = True
                else:
                    if silence_start_time is None:
                        silence_start_time = current_time
                
                # Auto-stop logic
                if speaking_started and silence_start_time:
                    if (current_time - silence_start_time) > SILENCE_DURATION_S:
                        print(f"{Fore.GREEN}Done.{Style.RESET_ALL}")
                        break
                
                # Timeout / Max Length safety (30 seconds)
                if (current_time - start_time) > 30:
                     print(f"{Fore.YELLOW}Max duration reached.{Style.RESET_ALL}")
                     break
            
            # Stop stream
            stream.stop_stream()
            stream.close()
            
            # Process Audio
            print("Processing...", end="\r")
            full_audio_bytes = b''.join(audio_buffer)
            audio_input = np.frombuffer(full_audio_bytes, dtype=np.float32)
            
            if len(audio_input) < 100:
                print("No audio detected.")
                continue

            input_values = torch.tensor(audio_input).unsqueeze(0)
            with torch.no_grad():
                logits = model(input_values).logits
            
            predicted_ids = torch.argmax(logits, dim=-1)
            transcription = processor.batch_decode(predicted_ids)[0]
            
            # Results
            print(" " * 20, end="\r") # Clear 'Processing...'
            print(f"You said: {Fore.WHITE}{transcription}{Style.RESET_ALL}")
            
            # Score & Diff
            ratio = Levenshtein.ratio(target_phonemes, transcription)
            score = int(ratio * 100)
            
            color = Fore.RED
            if score >= 50: color = Fore.GREEN
            elif score >= 30: color = Fore.YELLOW
            
            print(f"Score:    {color}{score}%{Style.RESET_ALL}")
            
            diff_view = print_diff(target_phonemes, transcription)
            print(f"Diff:     {diff_view}")
            print(f"{Fore.CYAN}(Legend: {Fore.GREEN}Right {Fore.RED}Wrong/Extra {Fore.YELLOW}Missing{Fore.CYAN}){Style.RESET_ALL}")
            
        except KeyboardInterrupt:
            print("\nstopping...")
            break
        except Exception as e:
            print(f"\nError: {e}")
            break
            
    p.terminate()

if __name__ == "__main__":
    main()

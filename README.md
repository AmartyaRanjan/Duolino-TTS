# Duolino TTS (Phoneme Scorer)

A real-time pronunciation checker optimized for **Indian English**. 

It uses:
- **Hugging Face Wav2Vec2** (`xlsr-53-espeak-cv-ft`) for phoneme recognition.
- **Google TTS** (`gTTS`) to generate accurate "Target Phonemes" in an Indian English accent.
- **Levenshtein Distance** to score your pronunciation against the native Indian English target.

## Features
- **Real-time Microphone Input**: Speaks valid Indian English targets and listens for your repetition.
- **Strict Phoneme Matching**: Compares the specific sounds (phonemes) you made vs. the native speaker.
- **Visual Diff**: Shows exactly which sounds you missed (Red/Green/Yellow).
- **Auto-Silence Detection**: Automatically stops recording when you stop speaking.

## Requirements
- Python 3.8+
- Internet Connection (for gTTS target generation)

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/<YOUR-USERNAME>/Duolino-TTS.git
   cd Duolino-TTS
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

   *Note: This will install `transformers`, `torch`, `pyaudio`, `gTTS`, `librosa`, etc.*

## Usage

1. **Run the main script**:
   ```bash
   python main.py
   ```

2. **Wait for initialization**:
   - On the first run, it will download the model (~1.2GB).
   - Once ready, you will see `Ready!` and a prompt.

3. **Practice**:
   - Enter a sentence (e.g., "Where are you going?").
   - The system will generate the target pronunciation internally.
   - Press **ENTER** and speak the sentence.
   - See your score!
     - **Green (Pass):** >50%
     - **Yellow:** 30-50%
     - **Red:** <30%

## Troubleshooting
- **No Audio Detected**: Ensure your microphone is set as the default recording device in Windows settings.
- **Import Errors**: Run `pip install -r requirements.txt` again to ensure all packages are present.

import numpy as np
import librosa

# Gera um tom sintético de 440 Hz (Lá4) com 2 segundos de duração
# (Para testar com uma música real, use: y, sr = librosa.load("sua_musica.mp3"))
sr = 22050
y = librosa.tone(440, sr=sr, duration=2.0)

# Extrai algumas características básicas
mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
mel_db = librosa.power_to_db(mel, ref=np.max)
mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
chroma = librosa.feature.chroma_stft(y=y, sr=sr)

print(f"librosa versão: {librosa.__version__}")
print(f"Amostras do áudio: {len(y)} | Taxa: {sr} Hz")
print(f"Shape do Espectrograma Mel: {mel_db.shape}")
print(f"Shape dos MFCCs: {mfcc.shape}")
print(f"Shape do Cromagrama: {chroma.shape}")

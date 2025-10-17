import os 
import librosa
from prophet import Prophet
from seaborn import lineplot

m = Prophet()
m.plot()

def main(): 
    file_path : str = os.path.join("data", "pump", "id_01", "normal", "00000000.wav") 
    y, sr = librosa.load(file_path, sr=None)  

if __name__ == '__main__': 
    main()

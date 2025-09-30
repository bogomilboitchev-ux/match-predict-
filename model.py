
import pickle
from config import MODEL_PATH

def load_model(path=MODEL_PATH):
    with open(path,'rb') as f:
        model = pickle.load(f)
    return model

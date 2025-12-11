import pandas as pd
import numpy as np
import os

import torch
from sentence_transformers import SentenceTransformer
#from sklearn.metrics.pairwise import cosine_similarity,cosine_distances

# Check GPU availability and display details
if torch.cuda.is_available():
    print(f"GPU is available: {torch.cuda.get_device_name(0)}")
else:
    print("GPU is not available, running on CPU.")
	
model = SentenceTransformer('AI-Growth-Lab/PatentSBERTa', device='cuda')

folder_path = './data/'
file_list = os.listdir(folder_path)
print(file_list)

os.makedirs("results", exist_ok=True)

for file_name in file_list:
    file_path = os.path.join(folder_path, file_name)
    data = pd.read_csv(file_path, encoding='utf-8')
    sentences = data.abstract.values
    embeddings = model.encode(sentences)

    emArray = [','.join(map(str, sub_arr)) for sub_arr in embeddings]
    idArray = data.applDocId.values

    c1 = pd.DataFrame({'APPL_DOC_ID': idArray})
    c2 = pd.DataFrame({'EMBEDDING': emArray})
    merged = pd.concat([c1, c2], axis=1)

    merged.to_csv(''.join(["results/", file_name.replace(".csv", ".txt")]), sep='\t', index=False, header=False)
    print(f"Results saved as {''.join(["results/", file_name.replace(".csv", ".txt")])}")


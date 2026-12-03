# test_bge.py
import torch
from sentence_transformers import SentenceTransformer

m = SentenceTransformer("BAAI/bge-m3", device="cuda",
                        model_kwargs={"torch_dtype": torch.float16})
v = m.encode(["IntegrityError on sale_order_line"], normalize_embeddings=True)
print(v.shape)                       # must print (1, 1024)
print(torch.cuda.memory_allocated() / 1e9, "GB GPU used")
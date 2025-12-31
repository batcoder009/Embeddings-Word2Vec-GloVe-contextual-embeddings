!pip install gensim

from gensim.models import Word2Vec
sentences = [
    ["i", "love", "dogs"],
    ["i", "love", "cats"],
    ["dogs", "are", "animals"],
    ["cats", "are", "animals"],
    ["i", "like", "animals"]
]

model = Word2Vec(
    sentences=sentences,
    vector_size=100,
    window=2,
    min_count=1,
    epochs=100
)
dog_vector = model.wv["dogs"]
print(dog_vector)

print("Similarities")
print(model.wv.similarity("dogs", "cats"))
print(model.wv.similarity("dogs", "animals"))

import gensim.downloader as api
glove_model = api.load("glove-wiki-gigaword-100")
king_vector = glove_model["king"]
print(king_vector)
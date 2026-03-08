import numpy as np
from openai import OpenAI

client = OpenAI()


def embed_query(text: str):

    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )

    vector = np.array(response.data[0].embedding).astype("float32")
    return vector.reshape(1, -1)
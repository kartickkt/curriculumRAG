from openai import OpenAI
import numpy as np

from dotenv import load_dotenv
load_dotenv()

client = OpenAI()

def embed_query(text: str):

    response = client.embeddings.create(
        model="text-embedding-3-large",
        input=text
    )

    vector = np.array(response.data[0].embedding).astype("float32")

    return vector.reshape(1, -1)
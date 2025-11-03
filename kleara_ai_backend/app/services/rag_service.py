import chromadb
import openai
import os

class RAGService:
    def __init__(self):
        self.client = chromadb.Client()
        self.collection = self.client.create_collection("game_knowledge_base")
        self.load_and_embed_knowledge_base()
        openai.api_key = os.getenv("OPENAI_API_KEY")

    def load_and_embed_knowledge_base(self, directory="knowledge_base"):
        documents = []
        for filename in os.listdir(directory):
            if filename.endswith(".txt"):
                with open(os.path.join(directory, filename), "r") as f:
                    documents.append(f.read())
        
        if documents:
            self.collection.add(
                embeddings=self.get_embeddings(documents),
                documents=documents,
                ids=[f"id{i}" for i in range(len(documents))]
            )

    def get_embeddings(self, texts):
        response = openai.Embedding.create(
            input=texts,
            model="text-embedding-3-small"
        )
        return [result['embedding'] for result in response['data']]

    def retrieve(self, query, n_results=3):
        query_embedding = self.get_embeddings([query])[0]
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )
        return results['documents'][0]

    def generate(self, user_status, retrieved_docs):
        prompt = f"""User's current status: {user_status}

Relevant information:
"""
        for doc in retrieved_docs:
            prompt += f"- {doc}\n"
        
        prompt += "\nBased on the user's status and the relevant information, provide a personalized recommendation for the next activity."

        response = openai.ChatCompletion.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that provides personalized recommendations for a therapy game."}, 
                {"role": "user", "content": prompt}
            ]
        )
        return response.choices[0].message.content

    def recommend(self, user_status):
        retrieved_docs = self.retrieve(user_status)
        recommendation = self.generate(user_status, retrieved_docs)
        return recommendation

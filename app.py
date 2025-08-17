import os
from dotenv import load_dotenv
load_dotenv()
import google.generativeai as genai
import chromadb
from chromadb.utils import embedding_functions

def get_embedding_function():
    """
    Returns an embedding function that uses the Google Generative AI API (Gemini) for generating embeddings.
    """
    # The library and underlying Google API clients typically look for "GOOGLE_API_KEY"
    api_key = os.environ.get("GEMINI_API_KEY") 
    
    if not api_key:
        # It's better to check for the standard environment variable name
        raise ValueError("GEMINI_API_KEY is not set in the environment variables.")
    
    # 1. CORRECTED THE CLASS NAME HERE
    # 2. The default model is 'models/embedding-001', which is what you want.
    #    You can specify a task_type if needed, e.g., "RETRIEVAL_DOCUMENT".
    return embedding_functions.GoogleGenerativeAiEmbeddingFunction(api_key=api_key)

#initialize cromadb client
chroma_client = chromadb.PersistentClient(path="chroma_persistent_storage")
collection_name = "documanet_qa_collection"
collection = chroma_client.get_or_create_collection(
    name=collection_name,
    embedding_function=get_embedding_function()
)

# try:
#     embedding_function = get_embedding_function()
#     print("Successfully created embedding function!")
# except ValueError as e:
#     print(e)

def load_documents(documents_dir):
    """
    Load documents from the 'documents' directory and add them to the ChromaDB collection.
    """
    print("Loading documents into the collection...")
    documents = []
    for filename in os.listdir(documents_dir):
        if filename.endswith(".txt"):
            with open(os.path.join(documents_dir, filename), 'r', encoding='utf-8') as file:
                content = file.read()
                collection.add(
                    documents=[content],
                    ids=[filename],
                    metadatas=[{"source": filename}]
                )
                documents.append({"id": filename, "text": content})  # <-- Add this line
    print("Documents loaded into the collection.")
    return documents  # <-- Add this line

def split_text(text, chunk_size=1000, chunk_overlap=200):
    """
    Splits text into smaller chunks for processing.
    """
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - chunk_overlap
    
    return chunks

# try:
#     test = split_text("This is a sample to split")
#     print("Its working")
# except Exception as e:
#     print(f"Error: {e}")

# Load documents from the specified directory
documents_dir = "/Users/tanush/Developer/Code/RAG/news_articles"
documents = load_documents(documents_dir)

print(f"Loaded {len(documents)} documents")

#function to query documents
def query_documents(question, n_result=2):
    """
    Query the ChromaDB collection for relevant documents based on the question.
    """
    results = collection.query(query_texts=[question], n_results=n_result)

    #extract the relevant information from the results
    relevant_chunks = [doc for sublist in results["documents"] for doc in sublist]
    print("===Querying documents===")
    return relevant_chunks

#function to generate response using gemini API
def generate_response(question, relevant_chunks):
    """
    Generate a response to the question using the Gemini API and relevant chunks.
    """
    context = "\n".join(relevant_chunks)
    prompt = (
        "You are an assistant for question-answering tasks. Use the following pieces of "
        "retrieved context to answer the question. If you don't know the answer, say that you "
        "don't know. Use three sentences maximum and keep the answer concise."
        "\n\nContext:\n" + context + "\n\nQuestion:\n" + question
    )

    try:
        model = genai.GenerativeModel("gemini-1.5-flash") 
        response = model.generate_content(prompt)
        answer = response.text
        return answer
    except Exception as e:
        print(f"Error generating response: {e}")
        return None

# Example query and response generation
question = "tell me about databricks"
relevant_chunks = query_documents(question)
answer = generate_response(question, relevant_chunks)

print(answer)
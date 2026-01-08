import os
from dotenv import load_dotenv
load_dotenv()

os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGSMITH_API_KEY")
os.environ["LANGCHAAIN_TRACING_V2"] = "true"
os.environ["LANGSMITH_PROJECT"] = os.getenv("LANGSMITH_PROJECT")

from langchain_openai import AzureChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from pprint import pprint
import requests

llm = ChatGroq(model="openai/gpt-oss-120b")
llm

from langchain_core.runnables import RunnablePassthrough, RunnableLambda
# Import ChatPromptTemplate to create structured prompts
from langchain_core.prompts import ChatPromptTemplate


# Define function to combine multiple documents into a single string
def stuff_docs(docs):
    # Join all document contents with double newlines for separation
    return "\n\n".join(doc.page_content for doc in docs)

# Define custom retriever function using API instead of local vector store
def retrieve_docs(query):
    """
    Perform similarity search using API endpoint
    Returns top 5 most relevant documents from the search API
    """
    # API endpoint URL
    api_url = "http://localhost:8000/api/v1/search"
    
    # Prepare request payload
    payload = {
        "query": query,
        "top_k": 5,
        "index_name": "bootcamp-embeddings-index1"
    }
    
    try:
        # Make POST request to the search API
        response = requests.post(
            api_url,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=30
        )
        
        # Raise exception for bad status codes
        response.raise_for_status()
        
        # Parse JSON response
        result = response.json()
        
        # Convert API response to LangChain Document objects
        # Assuming API returns list of documents with 'content' and 'metadata' fields
        # Adjust the field names based on your actual API response structure
        documents = []
        
        if isinstance(result, dict) and "documents" in result:
            # If API returns {"documents": [...]}
            for doc_data in result["documents"]:
                doc = Document(
                    page_content=doc_data.get("content", doc_data.get("page_content", "")),
                    metadata=doc_data.get("metadata", {})
                )
                documents.append(doc)
        elif isinstance(result, list):
            # If API returns a list directly
            for doc_data in result:
                doc = Document(
                    page_content=doc_data.get("content", doc_data.get("page_content", "")),
                    metadata=doc_data.get("metadata", {})
                )
                documents.append(doc)
        
        return documents
        
    except requests.exceptions.RequestException as e:
        print(f"Error calling search API: {e}")
        # Return empty list on error
        return []

# Create a chat prompt template with placeholders for context and question
prompt = ChatPromptTemplate.from_template(
    """
    Answer the following question based only on the provided context:
    <context>
    {context}
    </context>
    
    Question: {question}
    """
)

# Create a chat prompt template with placeholders for context and question
prompt = ChatPromptTemplate.from_template(
    """
    Answer the following question based only on the provided context:
    <context>
    {context}
    </context>
    
    Question: {question}
    """
)

# Build RAG chain using LangChain Expression Language (LCEL)
rag_chain = (
    # Create a dictionary with two keys:
    # - "context": retrieves docs using custom function, then stuffs them into a string
    # - "question": passes the input query through unchanged
    {"context": RunnableLambda(retrieve_docs) | RunnableLambda(stuff_docs), "question": RunnablePassthrough()}
    # Pipe the dictionary into the prompt template to format it
    | prompt 
    # Pipe the formatted prompt into the LLM to get the response
    | llm
)

# Define the query to ask
query = "Summarize kidnapping of Sita?"
# Invoke the RAG chain with the query
response = rag_chain.invoke(query)
# Print a header for the response
print("Response from RAG chain:")
# Print the content of the LLM's response
print(response.content)
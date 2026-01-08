"""
RAG Backend Module for Streamlit Interface
Reusable RAG functions that can be called from Streamlit UI
"""

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.prompts import ChatPromptTemplate
import requests
from typing import List, Optional

# Load environment variables
load_dotenv()

# Set up environment variables for API keys and tracing
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGSMITH_API_KEY", "")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGSMITH_PROJECT"] = os.getenv("LANGSMITH_PROJECT", "langchain-rag")


class RAGSearchEngine:
    """RAG Search Engine using Groq LLM and external search API."""
    
    def __init__(
        self,
        model_name: str = None,
        api_url: str = None,
        index_name: str = None,
        temperature: float = 0.7,
        max_tokens: int = 1024
    ):
        """
        Initialize RAG Search Engine.
        
        Args:
            model_name: Groq model name (defaults to env or "mixtral-8x7b-32768")
            api_url: Search API URL (defaults to env or localhost)
            index_name: Index name to search (defaults to env or default)
            temperature: LLM temperature
            max_tokens: Maximum tokens for response
        """
        # Get API key from environment
        self.groq_api_key = os.getenv("GROQ_API_KEY")
        if not self.groq_api_key:
            raise ValueError("GROQ_API_KEY must be set in .env file")
        
        # Get configuration from environment or use defaults
        self.model_name = model_name or os.getenv("GROQ_MODEL", "mixtral-8x7b-32768")
        self.api_url = api_url or os.getenv("SEARCH_API_URL", "http://localhost:8000/api/v1/search")
        self.index_name = index_name or os.getenv("INDEX_NAME", "bootcamp-embeddings-index1")
        
        # Initialize LLM
        self.llm = ChatGroq(
            groq_api_key=self.groq_api_key,
            model_name=self.model_name,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        # Default prompt template
        self.prompt = ChatPromptTemplate.from_template(
            """
            Answer the following question based only on the provided context:
            <context>
            {context}
            </context>
            
            Question: {question}
            """
        )
        
        # Build RAG chain
        self.rag_chain = None
        self.build_chain()
    
    def stuff_docs(self, docs: List[Document]) -> str:
        """
        Combine multiple documents into a single string.
        
        Args:
            docs: List of Document objects
            
        Returns:
            Combined document content
        """
        return "\n\n".join(doc.page_content for doc in docs)
    
    def retrieve_docs(self, query: str, top_k: int = 5) -> List[Document]:
        """
        Retrieve documents from search API.
        
        Args:
            query: Search query
            top_k: Number of documents to retrieve
            
        Returns:
            List of Document objects
        """
        # Prepare request payload
        payload = {
            "query": query,
            "top_k": top_k,
            "index_name": self.index_name
        }
        
        try:
            # Make POST request to the search API
            response = requests.post(
                self.api_url,
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=30
            )
            
            # Raise exception for bad status codes
            response.raise_for_status()
            
            # Parse JSON response
            result = response.json()
            
            # Convert API response to LangChain Document objects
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
            return []
    
    def build_chain(self, top_k: int = 5):
        """
        Build RAG chain using LangChain Expression Language (LCEL).
        
        Args:
            top_k: Number of documents to retrieve
        """
        self.rag_chain = (
            {
                "context": RunnableLambda(lambda q: self.retrieve_docs(q, top_k)) | RunnableLambda(self.stuff_docs),
                "question": RunnablePassthrough()
            }
            | self.prompt
            | self.llm
        )
    
    def query(self, question: str, top_k: int = 5) -> dict:
        """
        Query the RAG system.
        
        Args:
            question: Question to ask
            top_k: Number of documents to retrieve
            
        Returns:
            Dict with 'answer' and 'sources'
        """
        # Rebuild chain with updated top_k if needed
        self.build_chain(top_k)
        
        # Get response
        response = self.rag_chain.invoke(question)
        
        # Get source documents
        sources = self.retrieve_docs(question, top_k)
        
        return {
            "answer": response.content,
            "sources": sources
        }
    
    def update_settings(
        self,
        api_url: Optional[str] = None,
        index_name: Optional[str] = None,
        model_name: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None
    ):
        """
        Update RAG settings dynamically.
        
        Args:
            api_url: New search API URL
            index_name: New index name
            model_name: New model name
            temperature: New temperature
            max_tokens: New max tokens
        """
        # Update API URL and index if provided
        if api_url:
            self.api_url = api_url
        if index_name:
            self.index_name = index_name
        
        # Update LLM if model settings changed
        if model_name or temperature is not None or max_tokens:
            self.model_name = model_name or self.model_name
            temp = temperature if temperature is not None else self.llm.temperature
            tokens = max_tokens or self.llm.max_tokens
            
            self.llm = ChatGroq(
                groq_api_key=self.groq_api_key,
                model_name=self.model_name,
                temperature=temp,
                max_tokens=tokens
            )
            
            # Rebuild chain with new LLM
            self.build_chain()


# Standalone functions for backward compatibility
def stuff_docs(docs: List[Document]) -> str:
    """Combine multiple documents into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)


def retrieve_docs(query: str, api_url: str = None, index_name: str = None, top_k: int = 5) -> List[Document]:
    """
    Retrieve documents from search API.
    
    Args:
        query: Search query
        api_url: Search API URL (uses env if not provided)
        index_name: Index name (uses env if not provided)
        top_k: Number of documents to retrieve
        
    Returns:
        List of Document objects
    """
    api_url = api_url or os.getenv("SEARCH_API_URL", "http://localhost:8000/api/v1/search")
    index_name = index_name or os.getenv("INDEX_NAME", "bootcamp-embeddings-index1")
    
    payload = {
        "query": query,
        "top_k": top_k,
        "index_name": index_name
    }
    
    try:
        response = requests.post(
            api_url,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=30
        )
        response.raise_for_status()
        result = response.json()
        
        documents = []
        if isinstance(result, dict) and "documents" in result:
            for doc_data in result["documents"]:
                doc = Document(
                    page_content=doc_data.get("content", doc_data.get("page_content", "")),
                    metadata=doc_data.get("metadata", {})
                )
                documents.append(doc)
        elif isinstance(result, list):
            for doc_data in result:
                doc = Document(
                    page_content=doc_data.get("content", doc_data.get("page_content", "")),
                    metadata=doc_data.get("metadata", {})
                )
                documents.append(doc)
        
        return documents
        
    except requests.exceptions.RequestException as e:
        print(f"Error calling search API: {e}")
        return []


# Example usage
if __name__ == "__main__":
    # Initialize RAG search engine
    rag = RAGSearchEngine()
    
    print(f"Using API: {rag.api_url}")
    print(f"Using Index: {rag.index_name}")
    print(f"Using Model: {rag.model_name}")
    
    # Test query
    query = "Summarize kidnapping of Sita?"
    print(f"\nQuery: {query}")
    
    result = rag.query(query, top_k=5)
    
    print("\nResponse from RAG chain:")
    print(result["answer"])
    
    print("\nSources:")
    for i, doc in enumerate(result["sources"], 1):
        print(f"\n{i}. {doc.page_content[:200]}...")
        if doc.metadata:
            print(f"   Metadata: {doc.metadata}")

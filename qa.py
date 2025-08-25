from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.chat_models import ChatOllama
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser

from config import VECTOR_STORE_PATH, EMBEDDING_MODEL_NAME, LLM_MODEL

class QASystem:
    def __init__(self, vector_store_path: str):
        self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
        self.vector_store = Chroma(
            persist_directory=vector_store_path, # Use the provided path
            embedding_function=self.embeddings
        )
        self.retriever = self.vector_store.as_retriever(search_kwargs={'k': 3})
        self.llm = ChatOllama(model=LLM_MODEL)
        
        self.prompt = self._create_prompt_template()
        self.rag_chain = self._create_rag_chain()

    def _create_prompt_template(self):
        template = """
        Use the following context to answer the question.

Context: {context}

Question: {question}

Answer:
        """
        return ChatPromptTemplate.from_template(template)

    def _format_docs(self, docs):
        return "\n\n".join(
            f"Source: {doc.metadata['source']}, Page: {doc.metadata['page']}\nContent: {doc.page_content}"
            for doc in docs
        )

    def _create_rag_chain(self):
        return (
            {"context": self.retriever | self._format_docs, "question": RunnablePassthrough()}
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

    def answer_question(self, question: str):
        """Asks a question and returns the answer and source documents."""
        # Retrieve relevant documents first to pass them back for highlighting
        retrieved_docs = self.retriever.invoke(question)
        
        # Now invoke the full chain to get the answer
        answer = self.rag_chain.invoke(question)
        
        return {"answer": answer, "source_documents": retrieved_docs}

# Example usage
if __name__ == "__main__":
    qa_system = QASystem()
    question = "What is the main topic of the document?"
    result = qa_system.answer_question(question)
    
    print("Answer:", result["answer"])
    print("\nSources:")
    for doc in result["source_documents"]:
        print(f"  - Source: {doc.metadata['source']}, Page: {doc.metadata['page']}")
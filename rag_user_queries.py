from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS


from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama.llms import OllamaLLM

# Set logging for the queries
import logging

# logging.basicConfig()
# logging.getLogger("langchain.retrievers.multi_query").setLevel(logging.INFO)

### 1. Load pdf documents + create chunks ###
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Load and extract PDFs
loader = PyPDFDirectoryLoader("./data/")
docs = loader.load()

# 2. Preprocessing and chunking
text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=400)
chunks = text_splitter.split_documents(docs)

# 3. Generating embeddings with Ollama
embeddings = OllamaEmbeddings(model="nomic-embed-text:v1.5")

# 4. Storing in FAISS vector DB
vector_store = FAISS.from_documents(documents=chunks, embedding=embeddings)
# STORE IN VECTOR DB ON DISK
vector_store.save_local(
    folder_path="./vector_db_store", index_name="faiss_vector_index"
)

#############################
# 5. Retriver - Semantic Search + MultiQueryRetriever
from langchain.schema import Document
from langchain.retrievers.multi_query import MultiQueryRetriever

allowed_keys = {"source", "page_label", "total_pages"}

# TRAIL 1 NOT USED METHOD
def retrieve_sementic_search(query, _k=5):
    print(f"Performing similarity search on query... '{query}'")
    # results = vector_store.similarity_search("give me formula for Attention(Q, K, V )", k=3)
    results = vector_store.similarity_search_with_relevance_scores(query, k=_k)

    # for doc in results:
    #     doc.metadata = {k: v for k, v in doc.metadata.items() if k in allowed_keys}

    filtered_docs = []
    for doc_tuple in results:
        doc = doc_tuple[0]  # Extract the Document object
        filtered_metadata = {k: v for k, v in doc.metadata.items() if k in allowed_keys}

        # Create a new Document with filtered metadata but same page content
        filtered_doc = Document(
            page_content=doc.page_content, metadata=filtered_metadata
        )

        # Optionally keep the second tuple element (e.g., the score)
        filtered_docs.append((filtered_doc, doc_tuple[1]))
    # Save results to a file
    with open("semantic_search_results.txt", "w", encoding="utf-8") as f:
        for doc in filtered_docs:
            f.write(str(doc) + "\n===============>\n")

    return filtered_docs
    # return results

# TRAIL 2 NOT USED METHOD
def multi_query_retrieve_search(query, _k=5):
    from typing import List

    from langchain_core.output_parsers import BaseOutputParser
    from langchain_core.prompts import PromptTemplate
    from pydantic import BaseModel, Field

    # Output parser will split the LLM result into a list of queries
    class LineListOutputParser(BaseOutputParser[List[str]]):
        """Output parser for a list of lines."""

        def parse(self, text: str) -> List[str]:
            lines = text.strip().split("\n")
            # queries_count = len(list(filter(None, lines)))
            # lines.append(f"{queries_count}. {query}")
            # print(f"Parsed lines ({len(lines)}): {lines}")

            return list(filter(None, lines))  # Remove empty lines

    output_parser = LineListOutputParser()

    QUERY_PROMPT = PromptTemplate(
        input_variables=["question"],
        template="""You are an AI language model assistant. Your task is to generate five 
        different versions of the given user question to retrieve relevant documents from a vector 
        database. By generating multiple perspectives on the user question, your goal is to help
        the user overcome some of the limitations of the distance-based similarity search. 
        Provide these alternative questions separated by newlines.
        Original question: {question}""",
    )
    llm = OllamaLLM(model="llama3.1:8b", temperature=0)

    # Chain
    llm_chain = QUERY_PROMPT | llm | output_parser
    # Run
    retriever = MultiQueryRetriever(
        retriever=vector_store.as_retriever(),
        llm_chain=llm_chain,
        parser_key="lines",
    )  # "lines" is the key (attribute name) of the parsed output

    # Results
    # unique_docs = retriever.invoke({"question": str(query)})
    unique_docs = retriever.invoke(str(query))
    print(f"multiquery retriever results: {len(unique_docs)}")

    for doc in unique_docs:
        doc.metadata = {k: v for k, v in doc.metadata.items() if k in allowed_keys}
    with open("multiquery_retriever_results.txt", "w", encoding="utf-8") as f:
        for doc in unique_docs:
            f.write(str(doc) + "\n===============>\n")
    return unique_docs

# TRAIL 3 FINAL USED METHOD - Retriver
def multi_query_retrieve_search_v2(query, _k=4):

    llm = OllamaLLM(model="llama3.1:8b", temperature=0)
    # Initialize MultiQueryRetriever 
    multi_query_retriever = MultiQueryRetriever.from_llm(
        retriever=vector_store.as_retriever(search_kwargs={"k": _k}),
        llm=llm,
        include_original=True,  # Include the original query
    )
    # Retriever 
    unique_docs = multi_query_retriever.invoke(str(query))
    
    # Filter metadata to keep only allowed keys like source, page_label, total_pages
    for doc in unique_docs:
        doc.metadata = {k: v for k, v in doc.metadata.items() if k in allowed_keys}
            
    return unique_docs


#############################
### context + user query to LLM to generate response ###
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import trim_messages


# whole chat history
messages = []
# last 4 interactions (i.e 8 messages)
selected_messages = []
default_query = "What is the formula for Attention(Q, K, V )?"

# 6. LLM - ChatOllama
llm = OllamaLLM(model="llama3.1:8b", temperature=0)

prompt = ChatPromptTemplate.from_template(
    """Answer the following question only with the provided context:
<chat_history>
{chat_history}
</chat_history>
<context>
{context}
</context>
Question: {question}
"""
)


def generate_response(user_query):
    # results = retrieve_sementic_search(user_query)
    context_result = multi_query_retrieve_search_v2(user_query, 4)
    
    # langchain Chain
    chain = prompt | llm | StrOutputParser()

    print("✨ Response: ")
    
    # If you want to stream the response, uncomment below and comment the chain.invoke part
    # for event in chain.stream({"chat_history":messages, "context": results, "question": user_query}):
    #     print(event, end="", flush=True)

    response = chain.invoke(
        {
            "chat_history": selected_messages,
            "context": context_result,
            "question": user_query,
        }
    )
    return response


print("\nWelcome to LangChain Ollama demo!")
print(
    "This demo will load pdf documents, extract content, chunk it, generate embeddings, store in vector db, and then use semantic search to answer your query."
)
print(f"Default query is '{default_query}'")
while True: # indefinite loop for manual user queries
    print("\n------------------------------------------------\n")    
    user_query = input("You can type your query or hit Enter for default query:\n")
    if not user_query:
        user_query = default_query

    if user_query == "q":        
        break
    if user_query:
        # print(user_query)
        response = generate_response(user_query)

        # keep history of messages
        messages.append(HumanMessage(content=user_query))
        messages.append(AIMessage(content=response))
        
        # trim messages to store last 4 interactions (i.e 8 messages)
        selected_messages = trim_messages(
            messages,
            token_counter=len,  # <-- len will simply count the number of messages rather than tokens
            max_tokens=8,  # <-- allow up to last 8 messages i.e 4 interactions (question + answer).
            strategy="last",
            # Most chat models expect that chat history starts with either:
            # (1) a HumanMessage or
            # (2) a SystemMessage followed by a HumanMessage
            # start_on="human" makes sure we produce a valid chat history
            start_on="human",
            # Usually, we want to keep the SystemMessage
            # if it's present in the original history.
            # The SystemMessage has special instructions for the model.
            # include_system=True,
            allow_partial=False,
        )

        print(response)

        # See the conversational chat history till last 4 interactions
        # print("\n\nChat History:")
        # for msg in selected_messages:
        #     msg.pretty_print()

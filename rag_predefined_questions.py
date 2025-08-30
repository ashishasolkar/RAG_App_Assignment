from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS


from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_ollama.llms import OllamaLLM
from langchain_ollama import ChatOllama
import pandas as pd

# Set logging for the queries
import logging

# logging.basicConfig()
# logging.getLogger("langchain.retrievers.multi_query").setLevel(logging.INFO)

### 1. Load pdf documents + create chunks ###
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ragas_test import eval_using_ragas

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
### 4. context + user query to LLM to generate response ###
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import trim_messages

# keep track of  questions, contexts, answers for evaluation
questions = []
contexts = []
answers = []

#chat history
messages = []
#last 4 interactions (i.e 8 messages)
selected_messages = []
default_query = "What is the formula for Attention(Q, K, V )?"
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
    
    contexts.append([doc.page_content for doc in context_result])
    
    # langchain Chain
    chain = prompt | llm | StrOutputParser()

    print("✨ Response: ")
    
    # If you want to stream the response, uncomment below and comment the chain.invoke part
    # for event in chain.stream({"chat_history":messages, "context": results, "question": user_query}):
    #     print(event, end="", flush=True)

    response = chain.invoke(
        {
            "chat_history": "", #selected_messages,
            "context": context_result,
            "question": user_query,
        }
    )
    return response


print("\nWelcome to RAG App - using LangChain Ollama demo!")
print(
    "This demo will load pdf documents, extract content, chunk it, generate embeddings, store in vector db, and then use semantic search to answer predefined questions."
)

# Predefined questions for evaluation - answer will be generated using the context retrieved from the vector DB
questions_data = [
    {
        "reference": [
            "The formula for attention is Attention(Q, K, V) = softmax(QKT / √dk) * V"
        ],
        "question": ["What is the formula for Attention(Q, K, V )"],
        "answer": [
            "Attention(Q, K, V) = softmax(QKT / \u221adk) * V \n\nwhere Q is the matrix of queries, K is the matrix of keys, and V is the matrix of values."
        ],
        "retrieved_contexts": [],
    },
    {
        "reference": [
            "Ashish Vaswani is a author. He designed and implemented the first Transformer models and has been crucially involved in every aspect of this work"
        ],
        "question": ["who is ashish vaswani?"],
        "answer": [
            "Ashish Vaswani is one of the authors of the paper 'Attention Is All You Need' which introduced the Transformer model and its variants."
        ],
        "retrieved_contexts": [],
    },
    {
        "reference": [
            "The paper introduced the Transformer architecture, which relies entirely on self-attention mechanisms and removes recurrence and convolutions in sequence modeling."
        ],
        "question": [
            'What is the main contribution of the "Attention Is All You Need" paper?'
        ],
        "answer": [
            'The main contribution of the "Attention Is All You Need" paper is proposing a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. This model achieves state-of-the-art results in machine translation tasks while being more parallelizable and requiring significantly less time to train.'
        ],
        "retrieved_contexts": [],
    },
    {
        "reference": [
            "BERT stands for Bidirectional Encoder Representations from Transformers; its key innovation is pre-training deep bidirectional representations using a masked language modeling objective."
        ],
        "question": ["What does BERT stand for, and what is its key innovation?"],
        "answer": [
            "BERT stands for Bidirectional Encoder Representations from Transformers. Its key innovation is the ability to jointly condition on both left and right context in all layers, allowing it to be fine-tuned with just one additional output layer to create state-of-the-art models for a wide range of tasks."
        ],
        "retrieved_contexts": [],
    },
    {
        "reference": [
            "GPT-3 is known for its massive scale and zero-shot, few-shot, and one-shot learning capabilities enabled by training a 175 billion parameter autoregressive language model."
        ],
        "question": [
            "What is GPT-3 known for in the field of natural language processing?"
        ],
        "answer": [
            "GPT-3 is known for achieving strong performance on many NLP tasks and benchmarks in the zero-shot, one-shot, and few-shot settings. It shows strong performance on translation, question-answering, cloze tasks, as well as several tasks that require on-the-fly reasoning or domain adaptation."
        ],
        "retrieved_contexts": [],
    },
    {
        "reference": [
            "XLNet improves over BERT by using a permutation-based autoregressive training that models bidirectional contexts without masking, combining the benefits of autoregressive and autoencoding methods."
        ],
        "question": ["How does XLNet differ from BERT?"],
        "answer": [
            "According to the provided context, XLNet differs from BERT in several ways:\n\n1. Pre-training data: XLNet uses nearly 10 times more data than the original BERT.\n2. Batch size: XLNet is trained with a batch size eight times larger for half as many optimization steps, thus seeing four times as many sequences in pretraining compared to BERT.\n\nThese differences are mentioned in Section A.5 of Document(id='a132a182-0d0f-49a6-a78e-9ae0fd49c3eb', metadata={'source': 'data\\\\4_RoBERTa.pdf', 'total_pages': 13, 'page_label': '1'})."
        ],
        "retrieved_contexts": [],
    },
    {
        "reference": [
            "RoBERTa is a robustly optimized BERT approach which improves BERT’s performance by training longer with more data, removing the next sentence prediction task, and using dynamic masking."
        ],
        "question": ["What is RoBERTa, and how does it improve over BERT?"],
        "answer": [
            "RoBERTa is a robustly optimized BERT pretraining approach. It improves over BERT by aggregating several improvements to the BERT pretraining procedure, including dynamic masking, full-sentence processing without next sentence prediction loss, large mini-batches, and a larger byte-level BPE. Additionally, RoBERTa investigates two other important factors that have been under-emphasized in previous work: the data used for pretraining, and the number of training passes through the data."
        ],
        "retrieved_contexts": [],
    },
    {
        "reference": [
            "Self-attention enables the model to weigh the importance of different words in the input sequence regardless of their position, leading to better parallelization and capturing long-range dependencies."
        ],
        "question": [
            "What is the main advantage of using self-attention in the Transformer?"
        ],
        "answer": [
            "The main advantage of using self-attention in the Transformer is that it allows for significantly more parallelization and can reach a new state of the art in translation quality after being trained for as little as twelve hours on eight P100 GPUs. Additionally, self-attention reduces sequential computation to a constant number of operations, albeit at the cost of reduced effective resolution due to averaging attention-weighted positions."
        ],
        "retrieved_contexts": [],
    },
    {
        "reference": [
            "BERT uses masked language modeling (MLM) and next sentence prediction (NSP) as its pre-training tasks."
        ],
        "question": ["What pre-training tasks are used in BERT?"],
        "answer": [
            "BERT uses two unsupervised pre-training tasks:\n\n1. Masked Language Model (MLM): A random sample of the tokens in the input sequence is selected and replaced with a special token [MASK]. The MLM objective is a cross-entropy loss on predicting the masked tokens.\n2. Next Sentence Prediction (NSP): NSP is a binary classification loss for predicting whether two segments follow each other in the original text.\n\nThese tasks are used to pre-train BERT, which enables it to learn deep bidirectional representations from unlabeled text by jointly conditioning on both left and right context in all layers."
        ],
        "retrieved_contexts": [],
    },
    {
        "reference": [
            "GPT-3 performs few-shot learning by conditioning on a few examples provided in the prompt without gradient updates or fine-tuning."
        ],
        "question": ["How does GPT-3 handle few-shot learning?"],
        "answer": [
            "GPT-3 shows mixed results on commonsense reasoning tasks in the one and few-shot learning settings. It achieves significant improvement on OpenBookQA, but its performance is still over 20 points short of the overall SOTA. In reading comprehension tasks, GPT-3's few-shot performance is similar to a fine-tuned BERT Large baseline on the leaderboard."
        ],
        "retrieved_contexts": [],
    },
    {
        "reference": [
            "XLNet uses a generalized autoregressive pretraining method that considers all possible permutations of the factorization order, maximizing expected likelihood over permutations."
        ],
        "question": ["What is the architecture principle behind XLNet?"],
        "answer": [
            "Unfortunately, there is no mention of XLNet in the provided context. The documents appear to be related to various natural language processing (NLP) models and techniques, including BERT, GPT-3, and the Transformer model, but XLNet is not mentioned. If you have any specific questions about these models or would like me to answer a question based on the provided context, I'd be happy to help!"
        ],
        "retrieved_contexts": [],
    },
    {
        "reference": [
            "RoBERTa trains with larger mini-batches, longer sequences, dynamic masking, no next sentence prediction, and on more data compared to BERT."
        ],
        "question": [
            "What modifications does RoBERTa make to BERT\u2019s training procedure?"
        ],
        "answer": [
            'RoBERTa makes the following modifications to BERT\'s training procedure:\n\n1. Training the model longer, with bigger batches, over more data.\n2. Removing the next sentence prediction objective.\n3. Training on longer sequences.\n4. Dynamically changing the masking pattern applied to the training data.\n\nThese modifications are described in Section 3 of the paper "RoBERTa: A Robustly Optimized BERT Pretraining Approach".'
        ],
        "retrieved_contexts": [],
    },
]

print(f"Please note this will take some time as it will process {len(questions_data)} predefined questions for evaluation.")

for q_record in questions_data: # Loop through predefined questions for evaluation
    print("\n------------------------------------------------\n")
    user_query = q_record["question"][0]
    if user_query:
        print(user_query)
        response = generate_response(user_query)

        questions.append(user_query)
        answers.append(response)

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

        # Uncomment incase want to evaluate using ragas
        data = {
            "question": [user_query],
            "answer": [response],
            "retrieved_contexts": [contexts[-1]],
            "reference": [q_record["reference"][0]],
        }
        eval_result = eval_using_ragas(data)
        q_record["result"] = eval_result
        

print("\nEvaluation completed. Saving results to eval_result.md file.")
with open("eval_result.md", "w", encoding="utf-8") as f:
    for record in questions_data:
        # print(record)
        line = f"======================>\nQuestion: {record['question'][0]}\nResponse: {record['answer'][0]}\nReference: {record['reference'][0]}\nEval_Result: {record.get('result', '')}\n"
        f.write(line)
print("Results saved to eval_result.md file.")
#############################


### 1. Load pdf documents ###
#############################
### 1. Load pdf documents ###
#############################
### 1. Load pdf documents ###
#############################
### 1. Load pdf documents ###
#############################
### 1. Load pdf documents ###
#############################

from datasets import Dataset
from ragas import evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import (
    answer_relevancy,
    answer_correctness,
    context_recall,
    faithfulness,
)
from langchain_ollama.llms import OllamaLLM
from langchain_ollama import OllamaEmbeddings


llm = OllamaLLM(model="llama3.1:8b", temperature=0)
evaluator_llm = LangchainLLMWrapper(llm)

embeddings = OllamaEmbeddings(model="nomic-embed-text:v1.5")
evaluator_embeddings = LangchainEmbeddingsWrapper(embeddings)

# Sample evaluation dataset with required 'reference' and other fields
sample_data = {
    "question": ["What year was the Transformer paper published?"],
    "answer": ["The Transformer paper was published in 2017."],
    "retrieved_contexts": [
        [
            "The Transformer architecture was introduced in the paper 'Attention Is All You Need' published in 2017."
        ]
    ],
    "reference": ["The paper 'Attention Is All You Need' was published in 2017."],
}


def eval_using_ragas(data=sample_data):
    eval_dataset = Dataset.from_dict(data)
    result = evaluate(
        dataset=eval_dataset,
        metrics=[answer_relevancy, answer_correctness, context_recall, faithfulness],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
    )
    # print(f"{data['question'][0]} \n")
    print(result)
    return result


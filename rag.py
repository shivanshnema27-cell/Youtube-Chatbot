from langchain_groq import ChatGroq
from youtube_transcript_api import YouTubeTranscriptApi,TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel,RunnablePassthrough,RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_cloudflare.embeddings import CloudflareWorkersAIEmbeddings

load_dotenv()

video_id  =input("Enter you youtube video id")
yttapi = YouTubeTranscriptApi()
try:
    fetched_transcript  = yttapi.fetch(video_id=video_id , languages = ["en"])
    transcript_list = fetched_transcript.to_raw_data()
    transcript = " ".join(chunk['text'] for chunk in transcript_list) 

except TranscriptsDisabled:
    print("No captions available for this video")



splitter = RecursiveCharacterTextSplitter(chunk_size =1000 , chunk_overlap = 200)
chunks  = splitter.create_documents([transcript])


embeddings = CloudflareWorkersAIEmbeddings(
    model_name="@cf/baai/bge-small-en-v1.5"
)

vector_stores = FAISS.from_documents(chunks  , embeddings)


retriever = vector_stores.as_retriever(search_type ="similarity" , search_kwargs = {"k":4})


llm = ChatGroq(model ='openai/gpt-oss-120b')

prompt = PromptTemplate(
    template="""
    You are a helpful assistant.
    Answer ONLY from the provided transcript context.
    If the context is insufficient, just say you don't know.

    {context}
    Question: {question}

    input_variables = ['context', 'question']
"""
)


question = input("Enter your question")
retrieved_document = retriever.invoke(question)

def format_docs(retrieved_document):
    context_text = "\n\n".join(doc.page_content for doc in retrieved_document)
    return context_text



final_prompt = prompt.invoke({"context":format_docs(retrieved_document) , "question":question})


parellel_chains = RunnableParallel({
    "context" : retriever | RunnableLambda(format_docs),
    "question" : RunnablePassthrough()
})


parser = StrOutputParser()

main_chain = parellel_chains | prompt | llm | parser

result  = main_chain.invoke(question)


print(result)
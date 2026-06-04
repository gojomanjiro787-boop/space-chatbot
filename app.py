import os
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# Read the OpenAI API key from the environment (set it in your shell or a .env file).
# Never hardcode real keys in source code.
if not os.environ.get("OPENAI_API_KEY"):
    raise SystemExit(
        "OPENAI_API_KEY is not set. Set it first, e.g.\n"
        "  Windows : set OPENAI_API_KEY=sk-your-key\n"
        "  Mac/Linux: export OPENAI_API_KEY=sk-your-key"
    )

DATA_FOLDER = "data"
DB_FOLDER = "chroma_db"


# Step 1 + 2: load docs from the data folder and split into chunks
def load_documents():
    docs = []

    for file in os.listdir(DATA_FOLDER):
        path = os.path.join(DATA_FOLDER, file)
        if file.endswith(".pdf"):
            loader = PyPDFLoader(path)
        elif file.endswith(".txt"):
            loader = TextLoader(path, encoding="utf-8")
        else:
            continue
        docs.extend(loader.load())

    if not docs:
        raise Exception("No files found in the data folder!")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )
    chunks = splitter.split_documents(docs)
    print(f"Loaded {len(docs)} document(s) -> split into {len(chunks)} chunks.")
    return chunks


# Step 3 + 4: embed the chunks and save to chromadb
def create_vectorstore(chunks):
    print("Generating embeddings and storing in ChromaDB...")
    embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")
    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_FOLDER
    )
    print("Vector store created and saved.")
    return db


def load_vectorstore():
    print("Loading existing vector store from disk...")
    embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")
    db = Chroma(
        persist_directory=DB_FOLDER,
        embedding_function=embeddings
    )
    return db


# Step 5: build the retrieval QA chain
def build_chain(db):
    llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.2)

    my_prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="""You are AstroBot, a helpful assistant that answers questions about Space and Astronomy.
Use the context below to answer the question. If you are not sure, say so honestly.

Context:
{context}

Question: {question}

Answer:"""
    )

    retriever = db.as_retriever(search_type="similarity", search_kwargs={"k": 4})

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": my_prompt},
        return_source_documents=True
    )

    return chain


def main():
    print("Setting up AstroBot...")

    if os.path.exists(DB_FOLDER) and os.listdir(DB_FOLDER):
        db = load_vectorstore()
    else:
        chunks = load_documents()
        db = create_vectorstore(chunks)

    chain = build_chain(db)
    print("\nAstroBot is ready! Ask me anything about space. Type 'exit' to quit.\n")

    while True:
        question = input("You: ").strip()

        if not question:
            continue

        if question.lower() in ["exit", "quit"]:
            print("AstroBot: See you next time!")
            break

        result = chain.invoke({"query": question})
        print(f"\nAstroBot: {result['result']}\n")


if __name__ == "__main__":
    main()

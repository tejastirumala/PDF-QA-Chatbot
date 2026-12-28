
from dotenv import load_dotenv

load_dotenv()

# 1. Import required libraries

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import InMemoryVectorStore

import streamlit as st


# 2. Configure Gemini model

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)


# 3. Initialize session state

if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

if "message" not in st.session_state:
    st.session_state.message = []

if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False


# 4. Load Hugging Face embedding model

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# 5. PDF processing function

def document_process(path):

    # Load PDF
    loader = PyPDFLoader(path)

    docs = loader.load()

    print("Total PDF pages:", len(docs))


    # Split PDF into chunks

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    docs = splitter.split_documents(docs)

    print("Total text chunks:", len(docs))


    # Create embeddings and vector database

    vector_db = InMemoryVectorStore.from_documents(
        documents=docs,
        embedding=embedding
    )


    # Save vector database

    st.session_state.vector_db = vector_db

    st.session_state.document_uploaded = True

    print("PDF successfully stored in vector database!")


# 6. Streamlit interface

st.title("📄 Document Q&A Chatbot")

st.subheader("Ask anything about your PDF")


# 7. Upload PDF

if not st.session_state.document_uploaded:

    file = st.file_uploader(
        "Select your PDF file",
        type="pdf"
    )

    if file:

        with open("uploaded_document.pdf", "wb") as f:
            f.write(file.getvalue())

        with st.spinner("Processing PDF..."):

            document_process("uploaded_document.pdf")

        st.success("PDF processed successfully!")

        st.rerun()


# 8. Chatbot section

if st.session_state.document_uploaded and st.session_state.vector_db:

    # Display chat history

    for oneMessage in st.session_state.message:

        with st.chat_message(oneMessage["role"]):

            st.markdown(oneMessage["content"])


    # User question

    query = st.chat_input("Ask anything about your PDF")


    if query:

        # Display user question

        st.session_state.message.append({
            "role": "user",
            "content": query
        })

        with st.chat_message("user"):
            st.markdown(query)


        # 9. Retrieve relevant documents

        documents = st.session_state.vector_db.similarity_search(
            query=query,
            k=5
        )


        # 10. Prepare context with page numbers

        context = ""

        for doc in documents:

            page_number = doc.metadata.get("page", 0) + 1

            context += f"""
            Source Page: {page_number}

            Content:
            {doc.page_content}

            --------------------
            """


        # 11. Create prompt

        prompt = f"""
        You are a helpful PDF assistant.

        Answer the user's question using only the provided PDF context.

        If the answer is unavailable in the context,
        clearly say that you could not find it in the PDF.

        Always provide the source page number
        supporting your answer.

        PDF Context:
        {context}

        User Question:
        {query}
        """


        # 12. Generate answer using Gemini

        with st.spinner("Generating answer..."):

            result = llm.invoke(prompt)

            answer = result.text


        # 13. Display answer

        with st.chat_message("assistant"):

            st.markdown(answer)

            # Display retrieved source pages

            source_pages = sorted(set(
                doc.metadata.get("page", 0) + 1
                for doc in documents
            ))

            st.markdown("**📖 Retrieved PDF source pages:**")

            for page in source_pages:

                st.write(f"Page {page}")


        # 14. Save answer in chat history

        st.session_state.message.append({
            "role": "assistant",
            "content": answer
        })

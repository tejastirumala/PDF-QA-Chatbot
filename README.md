 📄 PDF Q&A Chatbot

An AI-powered PDF question-answering application built using Python, Streamlit, LangChain, Google Gemini, and Hugging Face Embeddings.

 ✨ Features

- Upload and process PDF documents.
- Extract and split PDF text into chunks.
- Generate embeddings using Hugging Face.
- Store document vectors using InMemoryVectorStore.
- Ask questions about PDF content.
- Generate contextual answers using Google Gemini.
- Retrieve relevant PDF pages as source references.

 Tech Stack

Python | Streamlit | LangChain | Google Gemini | Hugging Face | Sentence Transformers

 Installation

```bash
git clone https://github.com/YOUR_USERNAME/pdf-qa-chatbot.git
cd pdf-qa-chatbot
pip install -r requirements.txt
```

Create a `.env` file:

```env
GOOGLE_API_KEY=your_google_gemini_api_key
```

 Run Application

```bash
streamlit run app.py
```

 Workflow

PDF Upload → Text Extraction → Chunking → Embeddings → In-Memory Vector Store → Semantic Search → Gemini AI → Answer with Source Pages








PDF Upload → Text Extraction → Chunking → Embeddings → In-Memory Vector Store → Semantic Search → Gemini AI → Answer with Source Pages


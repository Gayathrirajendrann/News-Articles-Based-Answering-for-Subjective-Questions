import streamlit as st
import os
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import google.generativeai as genai
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
import requests

# Load API keys
load_dotenv()
newsdata_api_key = os.getenv("newsdata_api_key")   
google_api_key = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=google_api_key)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Fetch latest news articles from NewsData.io
def fetch_latest_news(query="latest", language="ta", page_size=10, domain=None):
    url = "https://newsdata.io/api/1/latest"
    params = {
        "q": query,
        "language": language,
        "size": page_size,
        "apiKey": newsdata_api_key,
        #"country": "IN"
    }
    if domain:
        params["domain"] = domain

    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
    except requests.exceptions.Timeout:
        st.error("⚠️ Connection to NewsData.io timed out. Please check your internet or try again.")
        return ""
    except requests.exceptions.RequestException as e:
        st.error(f"⚠️ Error fetching news: {e}")
        return ""

    data = response.json()
    if data.get("status") != "success":
        st.error(f"⚠️ News API Error: {data.get('message')}")
        return ""

    all_text = ""
    for article in data["results"]:
        content = article.get("content") or ""
        description = article.get("description") or ""
        title = article.get("title") or ""
        all_text += f"{title}\n{description}\n{content}\n"
    return all_text

# Split text into chunks
def get_text_chunks(text):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    return splitter.split_text(text)

# Create vector store with embeddings
def get_vector_store(chunks):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vector_store = FAISS.from_texts(chunks, embedding=embeddings)
    vector_store.save_local("faiss_index_news")

# Create the QA chain
def get_conversational_chain():
    prompt_template = """
    You are an AI assistant. Use only the information provided in the CONTEXT below to answer the QUESTION. If the answer is not directly available, you may cautiously offer a possible explanation or interpretation, but clearly state that it is your interpretation based only on the provided context. Never use information from outside the context, and never fabricate facts.
    If the question asks for an opinion or speculation, clearly state that the answer is an interpretation or possible reason based on the context provided.
    CONTEXT:
    {context}

    QUESTION:
    {question}

    ANSWER:
    """
    model = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash", temperature=0.3)
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    chain = load_qa_chain(model, chain_type="stuff", prompt=prompt)
    return chain

# Process the user question
def user_input(question):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    new_db = FAISS.load_local("faiss_index_news", embeddings, allow_dangerous_deserialization=True)
    docs = new_db.similarity_search(question)
    chain = get_conversational_chain()
    response = chain({"input_documents": docs, "question": question}, return_only_outputs=True)
    st.write("Reply:", response["output_text"])

# Streamlit UI
def main():
    st.set_page_config(page_title="News QA")
    st.header("RAG over News Articles", divider='rainbow')

    st.sidebar.title("News Settings")
    query = st.sidebar.text_input("Search News Topic", value="technology")
    language = st.sidebar.selectbox("Language", options=["en", "fr", "de", "es", "ta"], index=0)
    num_articles = st.sidebar.slider("Number of Articles", min_value=1, max_value=20, value=10)
    domain = st.sidebar.text_input(
        "Restrict to News Source Domain (e.g., thehindu.com)", value=""
    )

    if st.button("Fetch and Index News"):
        with st.spinner("Fetching and processing news articles..."):
            news_text = fetch_latest_news(
                query=query,
                language=language,
                page_size=num_articles,

                domain=domain if domain.strip() else None
            )
            if not news_text.strip():
                st.error("No news content was fetched. Please try again.")
            else:
                chunks = get_text_chunks(news_text)
                get_vector_store(chunks)
                st.success("News articles indexed successfully!")

    user_question = st.text_input("Ask a question about the news articles")
    if user_question:
        user_input(user_question)

if __name__ == "__main__":
    main()

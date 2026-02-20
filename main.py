import streamlit as st
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector_store import retriever

# --------------------------
# PAGE CONFIG
# --------------------------
st.set_page_config(
    page_title="AI Shopping Advisor",
    page_icon="🛍️",
    layout="wide"
)

# --------------------------
# CUSTOM CSS (UI MAGIC)
# --------------------------
st.markdown("""
<style>

/* ===== FULL BACKGROUND ===== */
.stApp {
    background: 
        linear-gradient(rgba(10,15,30,0.85), rgba(10,15,30,0.85)),
        url("https://images.unsplash.com/photo-1555529669-e69e7aa0ba9a?q=80&w=2070");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}

/* ===== TITLE ===== */
.main-title {
    font-size: 52px;
    font-weight: 800;
    text-align: center;
    color: #ffffff;
    letter-spacing: 1px;
}

.subtitle {
    text-align: center;
    font-size: 20px;
    color: #cbd5ff;
    margin-bottom: 40px;
}

/* ===== SIDEBAR ===== */
section[data-testid="stSidebar"] {
    background: linear-gradient(to bottom, #0f172a, #1e293b);
    color: white;
}

section[data-testid="stSidebar"] * {
    color: white !important;
}

/* ===== GLASS CARD ===== */
.glass-card {
    background: rgba(255, 255, 255, 0.08);
    backdrop-filter: blur(12px);
    padding: 25px;
    border-radius: 16px;
    margin-bottom: 20px;
    border: 1px solid rgba(255,255,255,0.15);
    transition: all 0.3s ease;
}

.glass-card:hover {
    transform: translateY(-5px);
    box-shadow: 0px 8px 25px rgba(0,0,0,0.5);
}

/* ===== BUTTONS ===== */
button[kind="primary"] {
    background: linear-gradient(45deg, #6366f1, #9333ea);
    border-radius: 12px;
    font-weight: bold;
    color: white;
}

/* ===== CHAT INPUT ===== */
.stChatInputContainer {
    background: rgba(255,255,255,0.1);
    backdrop-filter: blur(10px);
    border-radius: 20px;
}

/* ===== SLIDERS ===== */
.stSlider > div {
    color: #6366f1 !important;
}

/* ===== DIVIDERS ===== */
hr {
    border: 1px solid rgba(255,255,255,0.1);
}

</style>
""", unsafe_allow_html=True)


# --------------------------
# HEADER
# --------------------------
st.markdown("<div class='main-title'>🛍️ AI Shopping Advisor</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Find your perfect product powered by AI ✨</div>", unsafe_allow_html=True)

# --------------------------
# SIDEBAR
# --------------------------
st.sidebar.title("🎛 Smart Filters")
max_price = st.sidebar.slider("Maximum Price", 0, 500, 200)
min_rating = st.sidebar.slider("Minimum Rating", 0.0, 5.0, 3.5, 0.5)

# --------------------------
# LLM
# --------------------------
llm = OllamaLLM(model="gemma2:2b")

template = """
You are a professional shopping assistant.

Only use provided product data.
Recommend best matches clearly.
Keep response structured.

Product Data:
{products}

User Request:
{question}
"""

prompt = ChatPromptTemplate.from_template(template)
chain = prompt | llm

# --------------------------
# CHAT INPUT
# --------------------------
query = st.chat_input("Example: Best Kindle under 150 with 4+ rating")

if query:
    with st.spinner("✨ AI is searching the best products..."):

        docs = retriever.invoke(query)

        filtered_docs = []
        for doc in docs:
            price = doc.metadata.get("price", 0)
            rating = doc.metadata.get("rating", 0)

            if price is not None and rating is not None:
                if price <= max_price and rating >= min_rating:
                    filtered_docs.append(doc)

        if not filtered_docs:
            st.warning("No products match your filters.")
        else:
            formatted_products = "\n\n".join(
                [doc.page_content for doc in filtered_docs]
            )

            response = chain.invoke({
                "products": formatted_products,
                "question": query
            })

            st.markdown("### 🧠 AI Recommendation")
            st.write(response)

            st.markdown("---")
            st.markdown("### 🛒 Suggested Products")

            for doc in filtered_docs:
                name_line = doc.page_content.splitlines()[1]

                st.markdown(f"""
                <div class="glass-card">
                    <h4>{name_line}</h4>
                    <p><b>💰 Price:</b> ${doc.metadata.get("price")}</p>
                    <p><b>⭐ Rating:</b> {round(doc.metadata.get("rating", 0),1)}</p>
                </div>
                """, unsafe_allow_html=True)

import os
import streamlit as st
from huggingface_hub import InferenceClient
from dotenv import load_dotenv

# 1. Page Configuration
st.set_page_config(
    page_title="CodeLens AI | Beginner-Friendly Code Explainer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_dotenv()

# 2. Sidebar: Configuration & Free Hugging Face Token
with st.sidebar:
    st.title("⚙️ Configuration")
    hf_token = st.text_input(
        "Hugging Face Token (Free)",
        type="password",
        value=os.getenv("HF_TOKEN", ""),
        help="Get your free Read token at https://huggingface.co/settings/tokens",
    )

    st.markdown("---")
    st.subheader("Model Selection")
    selected_model = st.selectbox(
        "Open-Source Model",
        [
            "Qwen/Qwen2.5-Coder-7B-Instruct",
            "mistralai/Mistral-7B-Instruct-v0.3",
            "meta-llama/Llama-3.2-3B-Instruct",
        ],
        index=0,
    )

    st.subheader("Target Audience")
    explanation_level = st.selectbox(
        "Explanation Style",
        [
            "Absolute Beginner (ELI5 with metaphors)",
            "Computer Science Student (Balanced)",
            "Technical Deep-Dive (Under the hood)",
        ],
        index=0,
    )

    programming_lang = st.selectbox(
        "Programming Language",
        ["Auto-Detect", "Python", "C++", "Java", "JavaScript", "Go", "Rust", "SQL"],
        index=0,
    )

    include_optimization = st.checkbox("Include optimization tips & edge cases", value=True)
    st.markdown("---")
    st.info("🤗 Powered by Hugging Face Serverless Inference")

# 3. Main Page Header
st.title("🧠 CodeLens AI (Hugging Face Edition)")
st.caption("Translate complex code into crystal-clear, beginner-friendly explanations.")


# 4. Prompt Engineering Helper
def build_prompt(code: str, language: str, audience_style: str, suggest_optimizations: bool) -> str:
    opt_section = ""
    if suggest_optimizations:
        opt_section = "\n6. 💡 **Suggested Improvements & Edge Cases** — Highlight any potential edge cases, bugs, or clean-code recommendations."

    return f"""You are an expert computer science teacher and mentor. Explain the following source code to a student.

Explanation style: {audience_style}
Programming language: {language}

Structure your response in Markdown with EXACTLY these sections:

1. 📝 **What the Code Does** — A short, plain-language summary of the overall purpose.
2. ⚙️ **How It Works** — A step-by-step walkthrough of the logic, in the order it executes.
3. ⏱️ **Time Complexity** — State the Big-O time complexity and briefly justify it.
4. 💾 **Space Complexity** — State the Big-O space complexity and briefly justify it.
5. 🔑 **Important Functions & Variables** — A bullet list naming each key function/variable and its role.{opt_section}

Use simple analogies and metaphors if the audience is an "Absolute Beginner". Be accurate — do not
invent behavior the code does not have.

### Code Provided:
```{language.lower() if language != "Auto-Detect" else ""}
{code}
```
"""


# 5. Code Input Section
code_input = st.text_area(
    "Paste your code here",
    height=300,
    placeholder="def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)",
)

col1, col2 = st.columns([1, 5])
with col1:
    explain_clicked = st.button("🔍 Explain Code", type="primary", use_container_width=True)

st.markdown("---")

# 6. Inference Call
if explain_clicked:
    if not hf_token:
        st.error("⚠️ Please enter your Hugging Face token in the sidebar. Get a free one at https://huggingface.co/settings/tokens")
    elif not code_input.strip():
        st.warning("⚠️ Please paste some code to explain.")
    else:
        prompt = build_prompt(code_input, programming_lang, explanation_level, include_optimization)

        try:
            client = InferenceClient(model=selected_model, token=hf_token)

            with st.spinner(f"Analyzing your code with {selected_model}..."):
                response = client.chat_completion(
                    messages=[
                        {"role": "system", "content": "You are a helpful, precise coding tutor."},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=1200,
                    temperature=0.3,
                )
                explanation = response.choices[0].message.content

            st.success("Explanation ready!")
            st.markdown(explanation)

            st.download_button(
                "⬇️ Download Explanation (.md)",
                data=explanation,
                file_name="code_explanation.md",
                mime="text/markdown",
            )

        except Exception as e:
            st.error(f"❌ Something went wrong calling the Hugging Face API: {e}")
            st.caption(
                "Common causes: invalid/expired token, model not available via serverless inference, "
                "or rate limiting. Try switching models in the sidebar."
            )
else:
    st.info("👈 Paste code above, set your options in the sidebar, and click **Explain Code** to get started.")

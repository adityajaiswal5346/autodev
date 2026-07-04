from langchain_ollama import ChatOllama
from dotenv import load_dotenv

load_dotenv()

_llm = ChatOllama(
    model="qwen2.5-coder:7b",
    temperature=0,
    format="json"        # forces JSON output mode in Ollama
)

_llm_strong = ChatOllama(
    model="qwen2.5-coder:7b",
    temperature=0,
    format="json"
)

def get_structured_llm(schema, strong: bool = False):
    base = _llm_strong if strong else _llm
    return base.with_structured_output(schema)
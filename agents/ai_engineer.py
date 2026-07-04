from langchain_core.messages import SystemMessage, HumanMessage
from core.state import ProjectState, AIEngineerOutput
from utils import get_structured_llm


def ai_engineer_node(state: ProjectState) -> ProjectState:
    print("\n🤖 AI Engineer Agent running...")

    prd = state["prd"]
    architecture = state["architecture"]
    backend_code = state["backend_code"]
    execution_plan = state["execution_plan"]

    # Safely get ai_engineer instructions
    # Supervisor returns agent_instructions as a dict
    # the ai_engineer key inside it should be a string
    # but local models like qwen sometimes return it as a nested dict
    ai_instructions = execution_plan["agent_instructions"].get("ai_engineer", "none")

    # Handle case where local model returned a dict instead of string
    # e.g. {"focus": "none"} or {"instructions": "build RAG pipeline"}
    if isinstance(ai_instructions, dict):
        # Convert the whole dict to a string so we can work with it
        # this preserves whatever the model intended to say
        ai_instructions = str(ai_instructions)

    # Handle None case
    if not ai_instructions:
        ai_instructions = "none"

    # Now safe to call .lower() and check
    if ai_instructions.lower().strip() == "none":
        print("⏭️  No AI features needed — skipping AI Engineer")
        return {
            **state,
            "ai_workflow": AIEngineerOutput(needed=False).model_dump(),
            "current_agent": "ai_engineer"
        }

    structured_llm = get_structured_llm(AIEngineerOutput)

    system_prompt = """You are a senior AI engineer specializing in 
    LLM integration, RAG pipelines, and production AI systems.
    You design practical AI workflows that integrate cleanly with FastAPI backends.
    Write actual system prompts — not descriptions of what prompts should say.
    Be specific about which backend files import your AI modules."""

    user_prompt = f"""
    Design the complete AI workflow for this project.
    
    Project: {execution_plan['project_name']}
    AI features needed: {ai_instructions}
    
    Existing backend files to integrate with:
    {list(backend_code.get('code_files', {}).keys())}
    
    Existing backend env variables already defined:
    {backend_code.get('env_variables', [])}
    
    MVP features context:
    {prd['mvp_features']}
    
    Architecture context:
    {architecture.get('system_overview', '')}
    
    Requirements:
    - Write complete system prompts for each chain — not placeholders
    - Specify exactly which backend service file imports each AI module
    - Only add env variables not already in the backend list
    - If RAG is needed, specify exactly what data gets embedded
    """

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ]

    result: AIEngineerOutput = structured_llm.invoke(messages)

    print(f"✅ AI Engineer done — {len(result.prompt_chains)} prompt chains designed")

    return {
        **state,
        "ai_workflow": result.model_dump(),
        "current_agent": "ai_engineer"
    }
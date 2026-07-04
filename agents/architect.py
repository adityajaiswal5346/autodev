from langchain_core.messages import SystemMessage, HumanMessage
from core.state import ProjectState, ArchitectOutput
from utils import get_structured_llm

def architect_node(state: ProjectState) -> ProjectState:
    print("\n System Architect Agent running...")

    prd = state["prd"]
    execution_plan = state["execution_plan"]
    user_input = state["user_input"]
    architect_instructions = execution_plan["agent_instructions"]["architect"]


    # strong=True — this uses gpt-4o
    # Architect output feeds three parallel agents
    # Quality here multiplies downstream
    structured_llm = get_structured_llm(ArchitectOutput, strong=True)

    system_prompt = """You are a senior software architect.
    Design specific, complete architectures.
    Every table must have all necessary columns.
    Every endpoint must have method, path, and request/response shapes.
    Be concrete — name real tables, real routes, real columns."""

    user_prompt = f"""
    Design the complete technical architecture.
    
    Project: {execution_plan['project_name']}
    Stack preference: {user_input['stack_preference']}
    
    Features to architect:
    {prd['mvp_features']}
    
    User stories to support:
    {prd['user_stories']}
    
    Your focus: {architect_instructions}
    
    Requirements:
    - Design a users table at minimum with id, email, password_hash, created_at
    - Every MVP feature must have at least one supporting table
    - Every MVP feature must have at least one supporting API endpoint
    - Auth endpoints: POST /api/auth/register and POST /api/auth/login are required
    """

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ]

    result: ArchitectOutput = structured_llm.invoke(messages)

    # Architect writes three separate state keys
    # Split the single Pydantic object into three state slices
    architecture = {
        "tech_stack": result.tech_stack,
        "system_overview": result.system_overview,
        "services": result.services
    }
    db_schema = {
        "tables": [t.model_dump() for t in result.tables],
        "relationships": [r.model_dump() for r in result.relationships]
    }
    api_structure = {
        "endpoints": [e.model_dump() for e in result.endpoints]
    }

    print(f" Architect done — {len(result.tables)} tables, {len(result.endpoints)} endpoints")

    return {
        **state,
        "architecture": architecture,
        "db_schema": db_schema,
        "api_structure": api_structure,
        "current_agent": "architect"
    }
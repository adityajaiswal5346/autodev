from langchain_core.messages import SystemMessage, HumanMessage
from core.state import ProjectState, BackendOutput
from utils import get_structured_llm

def backend_engineer_node(state: ProjectState) -> ProjectState:
    print("\n  Backend Engineer Agent running...")

    prd = state["prd"]
    architecture = state["architecture"]
    db_schema = state["db_schema"]
    api_structure = state["api_structure"]
    execution_plan = state["execution_plan"]
    be_instructions = execution_plan["agent_instructions"]["backend_engineer"]

    # strong=True — gpt-4o for code generation
    # Backend code must match the schema exactly
    structured_llm = get_structured_llm(BackendOutput, strong=True)

    system_prompt = """You are a senior backend engineer.
    Generate complete FastAPI code with SQLAlchemy and Pydantic.
    SQLAlchemy models must match the exact table definitions provided.
    FastAPI routes must match the exact endpoint definitions provided.
    Write complete working code — not stubs."""

    # Format tables clearly for the prompt
    table_descriptions = []
    for table in db_schema['tables']:
        cols = [f"  {c['name']}: {c['type']}" for c in table['columns']]
        table_descriptions.append(f"{table['name']}:\n" + "\n".join(cols))

    # Format endpoints clearly for the prompt
    endpoint_descriptions = [
        f"{e['method']} {e['path']} — {e['description']}"
        for e in api_structure['endpoints']
    ]

    user_prompt = f"""
    Generate the complete FastAPI backend scaffold.
    
    Project: {execution_plan['project_name']}
    Tech stack: {architecture['tech_stack']}
    
    Database tables — generate SQLAlchemy models for EXACTLY these:
    {chr(10).join(table_descriptions)}
    
    API endpoints — generate FastAPI routes for EXACTLY these:
    {chr(10).join(endpoint_descriptions)}
    
    Features to implement:
    {prd['mvp_features']}
    
    Your focus: {be_instructions}
    
    Generate at minimum:
    - app/main.py
    - app/db/database.py
    - app/models/ one file per table
    - app/schemas/ one file per model
    - app/routes/ one file per feature group
    - app/core/config.py for settings
    """

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ]

    result: BackendOutput = structured_llm.invoke(messages)

    print(f" Backend done — {len(result.code_files)} files generated")

    return {
        **state,
        "backend_code": result.model_dump(),
        "current_agent": "backend_engineer"
    }
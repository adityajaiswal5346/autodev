from langchain_core.messages import SystemMessage, HumanMessage
from core.state import ProjectState, IntegrationOutput
from utils import get_structured_llm

def integration_node(state: ProjectState) -> ProjectState:
    print("\n Integration Agent running...")

    frontend_code = state["frontend_code"]
    backend_code = state["backend_code"]
    ai_workflow = state["ai_workflow"]
    api_structure = state["api_structure"]
    db_schema = state["db_schema"]

    # strong=True — catching mismatches requires careful reasoning
    structured_llm = get_structured_llm(IntegrationOutput, strong=True)

    system_prompt = """You are a senior integration engineer.
    Find concrete, specific mismatches between frontend and backend.
    Be precise — name the exact file, exact route, exact variable that mismatches.
    Do not give vague feedback."""

    frontend_api_file = frontend_code.get('code_files', {}).get('lib/api.ts', 'not generated')
    backend_files = list(backend_code.get('code_files', {}).keys())
    frontend_env = frontend_code.get('env_variables', [])
    backend_env = backend_code.get('env_variables', [])
    ai_env = ai_workflow.get('new_env_variables', []) if ai_workflow.get('needed') else []

    user_prompt = f"""
    Validate frontend/backend consistency.
    
    Frontend API calls (lib/api.ts):
    {frontend_api_file[:2000]}
    
    Defined backend routes:
    {[f"{e['method']} {e['path']}" for e in api_structure['endpoints']]}
    
    Backend files generated:
    {backend_files}
    
    Frontend env vars: {frontend_env}
    Backend env vars: {backend_env}
    AI env vars: {ai_env}
    
    DB tables defined: {[t['name'] for t in db_schema.get('tables', [])]}
    
    Check:
    1. Frontend API call paths vs backend route paths — exact match?
    2. All env variables from all agents collected with no duplicates?
    3. Backend model file exists for every DB table?
    4. No undefined imports in frontend code?
    """

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ]

    result: IntegrationOutput = structured_llm.invoke(messages)

    print(f"✅ Integration done — {len(result.mismatches)} mismatches, status: {result.status}")

    return {
        **state,
        "integration_report": result.model_dump(),
        "unified_structure": result.unified_structure,
        "current_agent": "integration"
    }
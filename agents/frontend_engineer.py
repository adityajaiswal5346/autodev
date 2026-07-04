from langchain_core.messages import SystemMessage, HumanMessage
from core.state import ProjectState, FrontendOutput
from utils import get_structured_llm

def frontend_engineer_node(state: ProjectState) -> ProjectState:
    print("\n Frontend Engineer Agent running...")

    prd = state["prd"]
    architecture = state["architecture"]
    api_structure = state["api_structure"]
    execution_plan = state["execution_plan"]
    fe_instructions = execution_plan["agent_instructions"]["frontend_engineer"]

    structured_llm = get_structured_llm(FrontendOutput)

    system_prompt = """You are a senior frontend engineer.
    Generate complete, working Next.js code with TypeScript and Tailwind.
    API call paths in your code must exactly match the endpoints provided.
    Write complete file contents — not stubs."""

    # Build a clean list of endpoints to inject
    # The frontend reads this and calls these exact paths
    endpoint_list = [
        f"{e['method']} {e['path']} — {e['description']}"
        for e in api_structure['endpoints']
    ]

    user_prompt = f"""
    Generate the complete Next.js frontend scaffold.
    
    Project: {execution_plan['project_name']}
    Tech stack: {architecture['tech_stack']}
    
    MVP features to build UI for:
    {prd['mvp_features']}
    
    Backend API endpoints — use these EXACT paths in your fetch calls:
    {chr(10).join(endpoint_list)}
    
    Your focus: {fe_instructions}
    
    Generate at minimum:
    - lib/api.ts with a function for every endpoint above
    - app/page.tsx as the landing page
    - app/dashboard/page.tsx as the main app page
    - components/auth/LoginForm.tsx
    """

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ]

    result: FrontendOutput = structured_llm.invoke(messages)

    print(f" Frontend done — {len(result.code_files)} files generated")

    return {
        **state,
        "frontend_code": result.model_dump(),
        "current_agent": "frontend_engineer"
    }
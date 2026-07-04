from langchain_core.messages import SystemMessage, HumanMessage
from core.state import ProjectState, SupervisorOutput
from utils import get_structured_llm

def supervisor_node(state: ProjectState) -> ProjectState:
    print("\n Supervisor Agent running...")

    user_input = state["user_input"]

    
    structured_llm = get_structured_llm(SupervisorOutput)

    system_prompt = """You are the Supervisor Agent of an AI software project team.
    Analyze the project idea and create a structured execution plan.
    Write specific, actionable instructions for each downstream agent."""

    user_prompt = f"""
    Analyze this software project and create an execution plan.
    
    Project idea: {user_input['idea']}
    Stack preference: {user_input['stack_preference']}
    Complexity: {user_input['complexity']}
    Category: {user_input['category']}
    
    For agent_instructions, use these exact keys:
    product_manager, architect, frontend_engineer, 
    backend_engineer, ai_engineer
    
    For ai_engineer, write "none" if this project needs no AI features.
    """

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ]

    
    result: SupervisorOutput = structured_llm.invoke(messages)

    print(f"✅ Supervisor done — {result.project_name}")

    # .model_dump() converts the Pydantic object to a plain dict
    # so it can be stored in the TypedDict state
    return {
        **state,
        "execution_plan": result.model_dump(),
        "current_agent": "supervisor",
        "status": "running",
        "errors": [],
        "retry_count": 0
    }
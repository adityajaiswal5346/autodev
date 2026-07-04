
from langchain_core.messages import SystemMessage, HumanMessage
from core.state import ProjectState, PRDOutput
from utils import get_structured_llm

def product_manager_node(state: ProjectState) -> ProjectState:
    print("\n Product Manager Agent running...")

    user_input = state["user_input"]
    execution_plan = state["execution_plan"]
    pm_instructions = execution_plan["agent_instructions"]["product_manager"]

    structured_llm = get_structured_llm(PRDOutput)

    system_prompt = """You are a senior Product Manager.
    Write detailed, engineering-ready PRDs.
    User stories must follow: As a [user], I want [action] so that [benefit]."""

    user_prompt = f"""
    Create a complete PRD for this project.
    
    Project: {execution_plan['project_name']}
    Summary: {execution_plan['project_summary']}
    Problem: {execution_plan['core_problem']}
    Scope: {execution_plan['estimated_scope']}
    Original idea: {user_input['idea']}
    
    Your focus: {pm_instructions}
    
    Write at least 5 MVP features and 5 user stories.
    Include a 3-phase roadmap.
    """

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ]

    result: PRDOutput = structured_llm.invoke(messages)

    print(f" PM done — {len(result.mvp_features)} features, {len(result.user_stories)} stories")

    return {
        **state,
        "prd": result.model_dump(),
        "current_agent": "product_manager"
    }
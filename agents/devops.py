from langchain_core.messages import SystemMessage, HumanMessage
from core.state import ProjectState, DevOpsOutput
from utils import get_structured_llm

def devops_node(state: ProjectState) -> ProjectState:
    print("\n DevOps Agent running...")

    architecture = state["architecture"]
    backend_code = state["backend_code"]
    integration_report = state["integration_report"]
    validation_report = state["validation_report"]
    execution_plan = state["execution_plan"]

    all_env_vars = integration_report.get("all_env_variables", [])

    structured_llm = get_structured_llm(DevOpsOutput)

    system_prompt = """You are a senior DevOps engineer.
    Generate complete, working deployment files — not templates.
    Every file must be immediately usable without modification.
    README must include clear setup steps for a new developer."""

    user_prompt = f"""
    Generate complete deployment configuration.
    
    Project: {execution_plan['project_name']}
    Tech stack: {architecture['tech_stack']}
    
    Backend packages:
    {backend_code.get('requirements', [])}
    
    All environment variables to include in .env.example:
    {all_env_vars}
    
    Quality score achieved: {validation_report.get('quality_score')}/100
    
    Generate working Dockerfiles for both frontend and backend.
    Generate a docker-compose.yml that starts postgres, backend, and frontend.
    README must explain what the project does and how to run it locally.
    """

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ]

    result: DevOpsOutput = structured_llm.invoke(messages)

    print("✅ DevOps done")
    print("\n ALL AGENTS COMPLETE")

    return {
        **state,
        "devops_config": result.model_dump(),
        "current_agent": "devops",
        "status": "complete"
    }
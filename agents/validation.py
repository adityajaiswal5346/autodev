from langchain_core.messages import SystemMessage, HumanMessage
from core.state import ProjectState, ValidationOutput
from utils import get_structured_llm

def validation_node(state: ProjectState) -> ProjectState:
    print("\n Validation Agent running...")

    prd = state["prd"]
    backend_code = state["backend_code"]
    frontend_code = state["frontend_code"]
    integration_report = state["integration_report"]
    db_schema = state["db_schema"]
    api_structure = state["api_structure"]
    retry_count = state.get("retry_count", 0)

    structured_llm = get_structured_llm(ValidationOutput)

    system_prompt = """You are a senior QA engineer.
    Classify issues strictly:
    critical_errors = things that would prevent the app from running at all
    warnings = things that should be fixed but don't block running
    Be strict on verdict — only fail if truly critical errors exist."""

    user_prompt = f"""
    Final quality check on this generated project scaffold.
    
    Integration status: {integration_report.get('status')}
    Remaining mismatches: {len(integration_report.get('mismatches', []))}
    
    Backend files: {list(backend_code.get('code_files', {}).keys())}
    Frontend files: {list(frontend_code.get('code_files', {}).keys())}
    
    Required tables: {[t['name'] for t in db_schema.get('tables', [])]}
    Required endpoints: {len(api_structure.get('endpoints', []))}
    Required features: {prd['mvp_features']}
    
    This is retry attempt {retry_count} of 2.
    
    Scoring guide:
    90-100: complete, consistent, runnable
    70-89: minor gaps but overall solid  
    50-69: significant gaps that need work
    below 50: critical issues that block running
    """

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ]

    result: ValidationOutput = structured_llm.invoke(messages)

    # Pydantic enforced ge=0, le=100 on quality_score
    # so we know this value is always valid
    print(f" Validation done — verdict: {result.verdict}, score: {result.quality_score}/100")

    return {
        **state,
        "validation_report": result.model_dump(),
        "current_agent": "validation"
    }


def should_continue(state: ProjectState) -> str:
    """Routing function — unchanged, this is graph logic not LLM logic"""
    validation_report = state.get("validation_report", {})
    retry_count = state.get("retry_count", 0)
    verdict = validation_report.get("verdict", "pass")

    if retry_count >= 2:
        print("  Max retries reached — forcing forward")
        return "devops"

    if verdict == "fail":
        print(f" Failed — retrying (attempt {retry_count + 1})")
        state["retry_count"] = retry_count + 1
        return "architect"

    return "devops"
import json
from graph import graph
from core.state import ProjectState


def run(
    idea: str,
    stack: str = "FastAPI + Next.js",
    complexity: str = "medium",
    category: str = "SaaS"
):
    """
    Entry point for running the full multi-agent graph.

    Builds the initial state with only user_input filled in.
    Everything else starts as None — agents fill in their
    sections as the graph executes node by node.
    """

    # This is the clean slate the graph starts from
    # Only user_input has values
    # Every other key is None — agents fill these in
    initial_state: ProjectState = {
        "user_input": {
            "idea": idea,
            "stack_preference": stack,
            "complexity": complexity,
            "category": category
        },

        # Supervisor fills this
        "execution_plan": None,

        # Product Manager fills this
        "prd": None,

        # Architect fills these three
        "architecture": None,
        "db_schema": None,
        "api_structure": None,

        # Parallel agents fill these
        "frontend_code": None,
        "backend_code": None,
        "ai_workflow": None,

        # Integration and Validation fill these
        "integration_report": None,
        "unified_structure": None,
        "validation_report": None,

        # DevOps fills this
        "devops_config": None,

        # System tracking — updated throughout the run
        "current_agent": None,
        "errors": [],
        "status": "pending",
        "retry_count": 0
    }

    print("\n" + "=" * 60)
    print("🚀  AI PROJECT SIMULATOR")
    print("=" * 60)
    print(f"💡  Idea      : {idea}")
    print(f"🔧  Stack     : {stack}")
    print(f"📊  Complexity: {complexity}")
    print(f"📁  Category  : {category}")
    print("=" * 60 + "\n")

    # graph.invoke() runs every node in the defined order
    # State is passed from node to node automatically
    # Returns the final state after all nodes complete
    final_state = graph.invoke(initial_state)

    # ─────────────────────────────────────────────
    # Print summary of what was generated
    # ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("📊  FINAL RESULTS")
    print("=" * 60)

    plan = final_state.get("execution_plan") or {}
    prd = final_state.get("prd") or {}
    db = final_state.get("db_schema") or {}
    api = final_state.get("api_structure") or {}
    fe = final_state.get("frontend_code") or {}
    be = final_state.get("backend_code") or {}
    val = final_state.get("validation_report") or {}
    devops = final_state.get("devops_config") or {}

    print(f"\n📋  Project       : {plan.get('project_name', 'N/A')}")
    print(f"📝  MVP Features  : {len(prd.get('mvp_features', []))}")
    print(f"🗄️   DB Tables     : {len(db.get('tables', []))}")
    print(f"🔌  API Endpoints : {len(api.get('endpoints', []))}")
    print(f"💻  Frontend Files: {len(fe.get('code_files', {}))}")
    print(f"⚙️   Backend Files : {len(be.get('code_files', {}))}")
    print(f"🔍  Quality Score : {val.get('quality_score', 'N/A')}/100")
    print(f"✅  Verdict       : {val.get('verdict', 'N/A')}")
    print(f"🚀  Status        : {final_state.get('status', 'N/A')}")

    # Print any warnings from validation
    warnings = val.get("warnings", [])
    if warnings:
        print(f"\n⚠️   Warnings ({len(warnings)}):")
        for w in warnings:
            print(f"    - {w}")

    # Print critical errors if any
    errors = val.get("critical_errors", [])
    if errors:
        print(f"\n❌  Critical Errors ({len(errors)}):")
        for e in errors:
            print(f"    - {e}")

    # ─────────────────────────────────────────────
    # Save full output to JSON
    # Open output.json after running to inspect
    # every agent's complete output in one place
    # ─────────────────────────────────────────────
    with open("output.json", "w", encoding="utf-8") as f:
        json.dump(final_state, f, indent=2, default=str)

    print(f"\n💾  Full output saved to output.json")
    print("=" * 60 + "\n")

    return final_state


if __name__ == "__main__":
    run(
        idea="Build an AI fitness app with workout tracking, personalized plans, and Stripe payments",
        stack="FastAPI + Next.js",
        complexity="medium",
        category="SaaS"
    )
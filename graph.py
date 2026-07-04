from langgraph.graph import StateGraph, END

# Import state from core/ folder
from core.state import ProjectState

# Import every agent node
from agents.supervisor import supervisor_node
from agents.product_manager import product_manager_node
from agents.architect import architect_node
from agents.frontend_engineer import frontend_engineer_node
from agents.backend_engineer import backend_engineer_node
from agents.ai_engineer import ai_engineer_node
from agents.integration import integration_node
from agents.validation import validation_node, should_continue
from agents.devops import devops_node


def build_graph():
    """
    This function builds the entire LangGraph execution graph.

    Every agent you wrote is a node here.
    Edges define which node runs after which.

    Three types of edges in this graph:
    1. Normal edge       → always goes from A to B
    2. Fan-out edge      → one node fans out to multiple (parallel)
    3. Conditional edge  → routing function decides which node runs next
    """

    # Create the graph and tell it the shape of state
    # LangGraph uses ProjectState to know what data flows through
    workflow = StateGraph(ProjectState)

    # ─────────────────────────────────────────────
    # Register every agent as a node
    # Argument 1: node name — used when defining edges
    # Argument 2: the function to call when this node runs
    # ─────────────────────────────────────────────
    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("product_manager", product_manager_node)
    workflow.add_node("architect", architect_node)
    workflow.add_node("frontend_engineer", frontend_engineer_node)
    workflow.add_node("backend_engineer", backend_engineer_node)
    workflow.add_node("ai_engineer", ai_engineer_node)
    workflow.add_node("integration", integration_node)
    workflow.add_node("validation", validation_node)
    workflow.add_node("devops", devops_node)

    # ─────────────────────────────────────────────
    # Define the entry point
    # This is the first node that runs when graph.invoke() is called
    # ─────────────────────────────────────────────
    workflow.set_entry_point("supervisor")

    # ─────────────────────────────────────────────
    # Sequential edges — linear part of the graph
    # Supervisor → PM → Architect run one after another
    # Each one must finish before the next starts
    # because each one reads from the previous one's output
    # ─────────────────────────────────────────────
    workflow.add_edge("supervisor", "product_manager")
    workflow.add_edge("product_manager", "architect")

    # ─────────────────────────────────────────────
    # Fan-out edges — parallel execution starts here
    # All three edges share "architect" as their source node
    # LangGraph detects this and runs the three targets
    # simultaneously in separate threads
    #
    # This works because Frontend, Backend, and AI Engineer
    # all depend on Architect output but NOT on each other
    # so there is no reason to wait — run all three at once
    # ─────────────────────────────────────────────
    workflow.add_edge("architect", "frontend_engineer")
    workflow.add_edge("architect", "backend_engineer")
    workflow.add_edge("architect", "ai_engineer")

    # ─────────────────────────────────────────────
    # Fan-in edges — parallel execution ends here
    # All three parallel agents point to "integration"
    # LangGraph waits for ALL THREE to finish
    # before it runs the integration node
    # This is the convergence point
    # ─────────────────────────────────────────────
    workflow.add_edge("frontend_engineer", "integration")
    workflow.add_edge("backend_engineer", "integration")
    workflow.add_edge("ai_engineer", "integration")

    # ─────────────────────────────────────────────
    # Normal edge — integration always goes to validation
    # ─────────────────────────────────────────────
    workflow.add_edge("integration", "validation")

    # ─────────────────────────────────────────────
    # Conditional edge — the self-correction loop
    # After validation runs, LangGraph calls should_continue()
    # That function reads the validation verdict from state
    # and returns either "architect" or "devops" as a string
    # LangGraph uses that string to look up which node to run
    #
    # The dict maps return values → node names:
    # "architect" → loops back to regenerate
    # "devops"    → proceeds to final step
    # ─────────────────────────────────────────────
    workflow.add_conditional_edges(
        "validation",       # after this node runs
        should_continue,    # call this routing function
        {
            "architect": "architect",   # loop back
            "devops": "devops"          # proceed forward
        }
    )

    # ─────────────────────────────────────────────
    # Final edge — devops is the terminal node
    # After devops runs the graph ends
    # ─────────────────────────────────────────────
    workflow.add_edge("devops", END)

    # compile() locks the graph structure
    # After this you cannot add more nodes or edges
    # It returns a runnable object you call .invoke() on
    return workflow.compile()


# Build the graph once at module level
# Every time you import graph.py this runs once
# and the compiled graph is reused
graph = build_graph()
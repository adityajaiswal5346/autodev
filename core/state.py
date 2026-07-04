from typing import TypedDict, Optional, List
from pydantic import BaseModel, Field


# ─────────────────────────────────────────────────────────────
# SECTION 1 — TypedDicts
# These define the shape of the shared ProjectState
# that flows through every node in the LangGraph
# Think of this as the shared whiteboard schema
# ─────────────────────────────────────────────────────────────

class UserInput(TypedDict):
    """
    What the user provides at the start.
    This is the only thing set before the graph runs.
    No agent ever writes to this — read only.
    """
    idea: str
    stack_preference: str
    complexity: str
    category: str


class ProjectState(TypedDict):
    """
    The single shared state object that flows through
    every node in the entire LangGraph.

    Every agent reads specific keys from this.
    Every agent writes back only its own keys.
    No agent talks to another agent directly —
    all communication happens through this object.
    """

    # ── Set by user — never modified by any agent ──
    user_input: UserInput

    # ── Written by Supervisor — read by all agents ──
    execution_plan: Optional[dict]

    # ── Written by Product Manager — read by Architect onwards ──
    prd: Optional[dict]

    # ── Written by Architect — split into 3 keys ──
    # because different downstream agents need different slices
    architecture: Optional[dict]      # → read by Frontend, Backend, AI Engineer
    db_schema: Optional[dict]         # → read by Backend Engineer only
    api_structure: Optional[dict]     # → read by Frontend and Backend Engineer

    # ── Written by parallel agents simultaneously ──
    frontend_code: Optional[dict]     # → written by Frontend Engineer
    backend_code: Optional[dict]      # → written by Backend Engineer
    ai_workflow: Optional[dict]       # → written by AI Engineer

    # ── Written by Integration and Validation agents ──
    integration_report: Optional[dict]
    unified_structure: Optional[dict]
    validation_report: Optional[dict]

    # ── Written by DevOps — final output ──
    devops_config: Optional[dict]

    # ── System tracking — updated by every agent ──
    current_agent: Optional[str]      # which agent just ran
    errors: Optional[List[str]]       # any errors caught during run
    status: Optional[str]             # pending → running → complete / failed
    retry_count: Optional[int]        # how many times validation looped back


# ─────────────────────────────────────────────────────────────
# SECTION 2 — Pydantic Output Schemas
# One schema per agent.
# These are passed to .with_structured_output()
# so the LLM is forced to return data matching
# these exact shapes — validated at the API level,
# not just hoped for via prompt instructions.
# ─────────────────────────────────────────────────────────────


# ── Supervisor Output ──────────────────────────────────────

class SupervisorOutput(BaseModel):
    """
    Supervisor reads user_input and produces this.
    agent_instructions is a dict keyed by agent name —
    each value is specific guidance the Supervisor writes
    for that agent based on the project context.
    This is how the Supervisor orchestrates without
    directly calling downstream agents.
    """
    project_name: str = Field(
        description="Clean, concise name for the project"
    )
    project_summary: str = Field(
        description="2-3 sentence summary of what this project is"
    )
    core_problem: str = Field(
        description="The core problem this project solves"
    )
    complexity_assessment: str = Field(
        description="simple/medium/complex with one line reasoning"
    )
    estimated_scope: str = Field(
        description="What the MVP realistically includes"
    )
    agent_instructions: dict = Field(
        description=(
            "Specific instructions per agent. "
            "Must contain keys: product_manager, architect, "
            "frontend_engineer, backend_engineer, ai_engineer. "
            "Set ai_engineer to 'none' if no AI features needed."
        )
    )


# ── Product Manager Output ─────────────────────────────────

class RoadmapPhase(BaseModel):
    """
    A single phase in the development roadmap.
    Nested inside PRDOutput.
    """
    phase: str = Field(description="Phase name e.g. Phase 1")
    duration: str = Field(description="Estimated duration e.g. 2 weeks")
    goals: List[str] = Field(description="Goals to achieve in this phase")


class PRDOutput(BaseModel):
    """
    Product Manager reads user_input and execution_plan.
    Produces a full PRD that every downstream agent
    uses as context for what they're building.
    """
    problem_statement: str = Field(
        description="Clear one paragraph problem description"
    )
    target_users: str = Field(
        description="Who will use this app and why"
    )
    mvp_features: List[str] = Field(
        description="List of MVP features — at least 5, each with a brief description"
    )
    user_stories: List[str] = Field(
        description="User stories in format: As a [user], I want [action] so that [benefit]"
    )
    future_features: List[str] = Field(
        description="Post-MVP features for later phases"
    )
    roadmap: List[RoadmapPhase] = Field(
        description="3-phase development roadmap"
    )


# ── System Architect Output ────────────────────────────────

class TableColumn(BaseModel):
    """
    A single column inside a database table.
    The Backend Engineer uses this to generate
    exact SQLAlchemy column definitions.
    """
    name: str = Field(description="Column name in snake_case")
    type: str = Field(description="SQL type e.g. VARCHAR(255), UUID, TIMESTAMP, INTEGER, BOOLEAN, TEXT")
    primary_key: bool = Field(default=False)
    unique: bool = Field(default=False)
    nullable: bool = Field(default=True)


class DBTable(BaseModel):
    """
    A single database table with all its columns.
    """
    name: str = Field(description="Table name in snake_case plural e.g. users, workout_sessions")
    columns: List[TableColumn] = Field(
        description="All columns — must include id, created_at at minimum"
    )


class TableRelationship(BaseModel):
    """
    Foreign key relationship between two tables.
    Uses from_table/to_table instead of from/to
    because 'from' is a reserved Python keyword.
    """
    from_table: str = Field(description="Table that holds the foreign key")
    to_table: str = Field(description="Table being referenced")
    type: str = Field(description="one_to_many, many_to_many, one_to_one")
    via: str = Field(description="The foreign key column name")


class APIEndpoint(BaseModel):
    """
    A single API endpoint.
    Both Frontend and Backend agents receive this —
    Frontend to write fetch calls,
    Backend to write FastAPI route handlers.
    Consistency is guaranteed because both read
    the exact same data from state.
    """
    method: str = Field(description="HTTP method: GET, POST, PUT, DELETE, PATCH")
    path: str = Field(description="Route path e.g. /api/auth/login")
    description: str = Field(description="What this endpoint does")
    auth_required: bool = Field(default=False)
    request_body: Optional[dict] = Field(
        default=None,
        description="Expected request body shape as key:type pairs"
    )
    response: Optional[dict] = Field(
        default=None,
        description="Expected response shape as key:type pairs"
    )


class ArchitectOutput(BaseModel):
    """
    Architect reads prd and execution_plan.
    This is the most critical output in the system —
    it feeds three parallel agents simultaneously.
    
    After the LLM returns this, the architect_node
    splits it into three separate state keys:
    - architecture  (tech_stack, system_overview, services)
    - db_schema     (tables, relationships)
    - api_structure (endpoints)
    """
    tech_stack: dict = Field(
        description="Technology choices with versions e.g. {frontend: Next.js 14, backend: FastAPI}"
    )
    system_overview: str = Field(
        description="Paragraph describing how all services connect"
    )
    services: List[str] = Field(
        description="List of services in the system e.g. frontend, backend, postgres, redis"
    )
    tables: List[DBTable] = Field(
        description="All database tables — every MVP feature must have supporting tables"
    )
    relationships: List[TableRelationship] = Field(
        description="All foreign key relationships between tables"
    )
    endpoints: List[APIEndpoint] = Field(
        description="All API endpoints — every MVP feature must have supporting endpoints. Always include POST /api/auth/register and POST /api/auth/login"
    )


# ── Frontend Engineer Output ───────────────────────────────

class FrontendOutput(BaseModel):
    """
    Frontend Engineer reads prd, architecture, api_structure.
    The api_structure injection is what forces
    frontend fetch calls to match backend routes exactly.
    """
    folder_structure: dict = Field(
        description="Complete Next.js folder tree as nested dict"
    )
    code_files: dict = Field(
        description=(
            "Map of filepath to complete file content. "
            "Must include at minimum: lib/api.ts, app/page.tsx, "
            "app/dashboard/page.tsx, components/auth/LoginForm.tsx"
        )
    )
    env_variables: List[str] = Field(
        description="All required environment variables e.g. NEXT_PUBLIC_API_URL"
    )
    dependencies: List[str] = Field(
        description="All required npm packages"
    )


# ── Backend Engineer Output ────────────────────────────────

class BackendOutput(BaseModel):
    """
    Backend Engineer reads prd, architecture, db_schema, api_structure.
    Gets db_schema to generate exact SQLAlchemy models.
    Gets api_structure to generate exact FastAPI routes.
    Both must match the Architect's definitions precisely.
    """
    folder_structure: dict = Field(
        description="Complete FastAPI folder tree as nested dict"
    )
    code_files: dict = Field(
        description=(
            "Map of filepath to complete file content. "
            "Must include: app/main.py, app/db/database.py, "
            "app/core/config.py, at least one model, schema, and route file"
        )
    )
    requirements: List[str] = Field(
        description="All Python packages for requirements.txt"
    )
    env_variables: List[str] = Field(
        description="All required environment variables e.g. DATABASE_URL, SECRET_KEY"
    )


# ── AI Engineer Output ─────────────────────────────────────

class PromptChain(BaseModel):
    """
    A single LLM prompt chain in the AI workflow.
    system_prompt must be the actual prompt text —
    not a description of what the prompt should say.
    """
    name: str = Field(description="Chain identifier name")
    purpose: str = Field(description="What this chain does in the app")
    system_prompt: str = Field(
        description="The actual complete system prompt text to use"
    )
    input_variables: List[str] = Field(
        description="Variables injected into the prompt at runtime"
    )
    output_format: str = Field(
        description="Description of the expected output format"
    )


class VectorDBConfig(BaseModel):
    """ChromaDB or similar vector store configuration."""
    needed: bool
    provider: str = Field(default="ChromaDB")
    collections: List[dict] = Field(
        default=[],
        description="List of collections with name and purpose"
    )


class RAGPipeline(BaseModel):
    """Retrieval Augmented Generation pipeline configuration."""
    needed: bool
    data_sources: List[str] = Field(default=[])
    embedding_model: str = Field(default="text-embedding-3-small")
    retrieval_strategy: str = Field(default="top-k similarity search")


class AIEngineerOutput(BaseModel):
    """
    AI Engineer reads prd, architecture, backend_code.
    Reads backend_code specifically so it knows which
    service files already exist and can write
    integration_points that reference real file paths.
    
    If needed=False the node skips immediately —
    no LLM call made, no cost incurred.
    """
    needed: bool = Field(
        description="Whether this project requires AI features"
    )
    models_used: List[dict] = Field(
        default=[],
        description="List of {model, purpose} dicts"
    )
    prompt_chains: List[PromptChain] = Field(
        default=[],
        description="All LLM prompt chains in the application"
    )
    vector_db: Optional[VectorDBConfig] = Field(default=None)
    memory_strategy: str = Field(
        default="",
        description="How conversation or user memory is handled"
    )
    rag_pipeline: Optional[RAGPipeline] = Field(default=None)
    integration_points: List[str] = Field(
        default=[],
        description="Which backend service files import AI modules"
    )
    new_env_variables: List[str] = Field(
        default=[],
        description="New env variables needed on top of backend env variables"
    )


# ── Integration Agent Output ───────────────────────────────

class Mismatch(BaseModel):
    """
    A single inconsistency found between frontend and backend.
    type categorises what kind of mismatch it is.
    fix is the exact change needed to resolve it.
    """
    type: str = Field(
        description="api_route | env_variable | model_name | import | schema"
    )
    description: str = Field(
        description="Exactly what is wrong"
    )
    frontend_value: str = Field(
        default="",
        description="What the frontend says"
    )
    backend_value: str = Field(
        default="",
        description="What the backend says"
    )
    fix: str = Field(
        description="The exact change to make to resolve this"
    )


class IntegrationOutput(BaseModel):
    """
    Integration agent is the convergence point after parallel execution.
    It reads all three parallel agent outputs simultaneously
    and checks they are consistent with each other.
    
    all_env_variables consolidates env vars from all agents
    into one list — the DevOps agent uses this to generate .env.example
    """
    mismatches: List[Mismatch] = Field(
        default=[],
        description="All inconsistencies found between frontend and backend"
    )
    fixes_applied: List[str] = Field(
        default=[],
        description="Description of each fix applied to the unified structure"
    )
    all_env_variables: List[str] = Field(
        description=(
            "Consolidated list of ALL env variables from ALL agents — "
            "no duplicates, used by DevOps to generate .env.example"
        )
    )
    unified_structure: dict = Field(
        default={},
        description="The merged project folder structure"
    )
    status: str = Field(
        description="clean = no issues, fixed = issues resolved, issues_remain = still has problems"
    )


# ── Validation Agent Output ────────────────────────────────

class ValidationOutput(BaseModel):
    """
    Validation agent reads the broadest context of any agent.
    It checks everything before the graph proceeds to DevOps.
    
    verdict drives the conditional edge:
    - pass / warn → proceed to DevOps
    - fail → loop back to Architect (max 2 retries)
    
    quality_score has ge=0, le=100 enforced by Pydantic —
    the LLM cannot return a value outside this range.
    """
    critical_errors: List[str] = Field(
        default=[],
        description="Issues that would prevent the app from running at all"
    )
    warnings: List[str] = Field(
        default=[],
        description="Issues that should be fixed but don't block running"
    )
    quality_score: int = Field(
        description="Overall quality score 0-100",
        ge=0,
        le=100
    )
    verdict: str = Field(
        description="pass = complete and runnable, warn = minor issues, fail = critical errors"
    )
    missing_files: List[str] = Field(
        default=[],
        description="Files that should exist based on the schema but were not generated"
    )
    suggested_fixes: List[str] = Field(
        default=[],
        description="Specific actionable fixes for the issues found"
    )


# ── DevOps Agent Output ────────────────────────────────────

class HostingOption(BaseModel):
    """A single cloud hosting recommendation."""
    provider: str = Field(description="Provider name e.g. Railway, Render, Fly.io")
    reason: str = Field(description="Why this provider fits this project")
    free_tier: bool = Field(description="Whether a usable free tier exists")


class DevOpsOutput(BaseModel):
    """
    DevOps is the terminal node — last before END.
    It reads the fully validated project state and
    generates everything needed to run and deploy it.
    
    all_env_variables comes from integration_report
    which consolidated env vars from all three parallel agents.
    
    Every string field here is complete file content —
    not a template, not a description, actual file content
    that goes directly into the downloadable zip.
    """
    dockerfile_backend: str = Field(
        description="Complete Dockerfile content for the FastAPI backend"
    )
    dockerfile_frontend: str = Field(
        description="Complete Dockerfile content for the Next.js frontend"
    )
    docker_compose: str = Field(
        description="Complete docker-compose.yml with postgres, backend, and frontend services"
    )
    env_example: str = Field(
        description="Complete .env.example with all variables and explanatory comments"
    )
    readme: str = Field(
        description="Complete README.md with project description, setup steps, and usage"
    )
    gitignore: str = Field(
        description="Complete .gitignore for Next.js + FastAPI + Python stack"
    )
    hosting_options: List[HostingOption] = Field(
        description="2-3 hosting recommendations suited to this stack"
    )
    setup_commands: List[str] = Field(
        description="Ordered list of commands a new developer runs to get the project running"
    )
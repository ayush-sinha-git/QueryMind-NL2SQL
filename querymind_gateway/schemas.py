"""Request/response models for the classification gateway (`POST /query`).

The classifier returns an `IntentDecision`; main.py converts it to one of the
four response shapes (chat, refusal, clarification, query) discriminated by `route`.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


MAX_SUB_QUESTIONS = 3


class ConversationTurn(BaseModel):
    """One earlier user/assistant message, sent back so follow-ups can be resolved."""
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class QueryRequest(BaseModel):
    """A raw user message plus up to 12 prior turns. `tenant_id` lets the server attach the database vocabulary."""
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=8000)
    context: list[ConversationTurn] = Field(default_factory=list, max_length=12)
    # Optional workspace: lets the router see the database's table/column names.
    tenant_id: str | None = Field(default=None, max_length=64)
    # Filled in by the server from tenant_id; never trusted from the client.
    vocabulary: str | None = Field(default=None, max_length=6000)

    @model_validator(mode="after")
    def query_must_not_be_blank(self) -> "QueryRequest":
        """Reject whitespace-only messages."""
        if not self.query.strip():
            raise ValueError("query must not be blank")
        return self


class IntentDecision(BaseModel):
    """The classifier's validated decision.

    Exactly one output field is required for the chosen route; `sub_questions`
    only applies to the query route.
    """
    model_config = ConfigDict(extra="forbid")

    route: Literal["chat", "clarification", "query", "refusal"]
    response: str | None = None
    clarification_question: str | None = None
    actionable_query: str | None = None
    # Set only when the user asked several independent things at once; each item
    # is a standalone question answered by its own query.
    sub_questions: list[str] | None = None
    # Independent asks beyond MAX_SUB_QUESTIONS; reported so none vanish silently.
    skipped_sub_questions: list[str] | None = None

    @model_validator(mode="after")
    def normalize_sub_questions(self) -> "IntentDecision":
        """Clean sub-questions: a lone one is dropped, the first MAX_SUB_QUESTIONS are kept and the rest reported as skipped."""
        cleaned = [q.strip() for q in (self.sub_questions or []) if q and q.strip()]
        # A single "sub-question" adds nothing over actionable_query.
        self.sub_questions = cleaned[:MAX_SUB_QUESTIONS] if len(cleaned) > 1 else []
        self.skipped_sub_questions = cleaned[MAX_SUB_QUESTIONS:] if len(cleaned) > 1 else []
        if self.route != "query":
            self.sub_questions = []
            self.skipped_sub_questions = []
        return self

    @model_validator(mode="after")
    def require_route_output(self) -> "IntentDecision":
        """Each route must supply its own non-empty output (response, clarification question or actionable query)."""
        required_output = {
            "chat": self.response,
            "refusal": self.response,
            "clarification": self.clarification_question,
            "query": self.actionable_query,
        }[self.route]
        if not required_output or not required_output.strip():
            raise ValueError(f"{self.route} route requires its corresponding output")
        return self


class ChatResponse(BaseModel):
    """Reply for greetings and capability questions."""

    route: Literal["chat"] = "chat"
    response: str


class RefusalResponse(BaseModel):
    """Polite refusal of a request to modify data (QueryMind is read-only)."""

    route: Literal["refusal"] = "refusal"
    response: str


class ClarificationResponse(BaseModel):
    """A single targeted question when the request is too ambiguous to query."""

    route: Literal["clarification"] = "clarification"
    clarification_question: str


class QueryResponse(BaseModel):
    """A standalone, actionable data question for the NL2SQL pipeline, optionally split into independent sub-questions."""

    route: Literal["query"] = "query"
    actionable_query: str
    sub_questions: list[str] = Field(default_factory=list)
    skipped_sub_questions: list[str] = Field(default_factory=list)


GatewayResponse = Annotated[
    ChatResponse | ClarificationResponse | QueryResponse | RefusalResponse,
    Field(discriminator="route"),
]

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, model_validator


class DecisionOption(str, Enum):
    """Permitted investment recommendations."""

    RECOMMEND = "recommend_investment"
    RECOMMEND_WITH_CONDITIONS = "recommend_with_conditions"
    WATCHLIST = "watchlist_pending_evidence"
    DO_NOT_RECOMMEND = "do_not_recommend"


class SimulationStage(str, Enum):
    """Stages of the investment committee simulation."""

    BRIEFING = "briefing"
    INITIAL_RECOMMENDATION = "initial_recommendation"
    THESIS_EXAMINATION = "thesis_examination"
    RISK_CHALLENGE = "risk_challenge"
    STRESS_TEST = "stress_test"
    FINAL_RECOMMENDATION = "final_recommendation"
    DEBRIEF = "debrief"


class ClaimStatus(str, Enum):
    """Relationship between a learner claim and available evidence."""

    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    UNSUPPORTED = "unsupported"
    CONTRADICTED = "contradicted"
    NOT_CHECKABLE = "not_checkable"


class NextAction(str, Enum):
    """Actions available to the investment committee policy."""

    ASK_OPENING_THESIS = "ask_opening_thesis"
    REQUEST_EVIDENCE = "request_evidence"
    CHALLENGE_CONTRADICTION = "challenge_contradiction"
    CORRECT_NUMERICAL_ERROR = "correct_numerical_error"
    EXPLORE_UNCOVERED_ISSUE = "explore_uncovered_issue"
    REQUEST_IMPLICATION = "request_implication"
    INTRODUCE_COUNTERARGUMENT = "introduce_counterargument"
    RUN_STRESS_TEST = "run_stress_test"
    REQUEST_FINAL_RECOMMENDATION = "request_final_recommendation"


class ScenarioContext(BaseModel):
    """Professional context and boundaries for a case."""

    purpose: str = Field(min_length=20)
    decision: str = Field(min_length=10)
    constraints: list[str] = Field(min_length=1)


class MaterialIssue(BaseModel):
    """A financial issue that the simulation should examine."""

    issue_id: str = Field(pattern=r"^[a-z0-9_]+$")
    title: str = Field(min_length=3)
    priority: int = Field(ge=1)
    concepts: list[str] = Field(min_length=1)
    expected_reasoning: list[str] = Field(min_length=1)


class CaseSpec(BaseModel):
    """Complete specification for one investment simulation case."""

    case_id: str = Field(pattern=r"^[a-z0-9_]+$")
    title: str = Field(min_length=5)

    company_name: str = Field(min_length=2)
    source_reference: str = Field(min_length=5)
    cutoff_date: str

    learner_role: str = Field(min_length=5)
    committee_role: str = Field(min_length=5)

    maximum_questions: int = Field(ge=3, le=15)

    scenario: ScenarioContext
    decision_options: list[DecisionOption] = Field(min_length=2)
    material_issues: list[MaterialIssue] = Field(min_length=1)
    common_errors: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_unique_values(self) -> CaseSpec:
        issue_ids = [issue.issue_id for issue in self.material_issues]

        if len(issue_ids) != len(set(issue_ids)):
            raise ValueError("Each material issue must have a unique issue_id.")

        priorities = [issue.priority for issue in self.material_issues]

        if len(priorities) != len(set(priorities)):
            raise ValueError("Each material issue must have a unique priority.")

        if len(self.decision_options) != len(set(self.decision_options)):
            raise ValueError("Decision options must not contain duplicates.")

        return self


class Recommendation(BaseModel):
    """An analyst's initial or final investment recommendation."""

    decision: DecisionOption
    thesis: str = Field(min_length=20)
    supporting_claims: list[str] = Field(min_length=1)
    material_risk: str = Field(min_length=10)
    unresolved_uncertainty: str = Field(min_length=10)
    confidence: int = Field(ge=0, le=100)


class ClaimAssessment(BaseModel):
    """Assessment of one claim made by the learner."""

    claim_text: str = Field(min_length=1)
    status: ClaimStatus
    evidence_ids: list[str] = Field(default_factory=list)
    explanation: str = Field(default="")


class AnswerAssessment(BaseModel):
    """Structured assessment of one learner response."""

    question_addressed: bool

    issues_addressed: list[str] = Field(default_factory=list)
    claims: list[ClaimAssessment] = Field(default_factory=list)

    evidence_quality: int = Field(ge=0, le=4)
    reasoning_depth: int = Field(ge=0, le=4)

    numerical_errors: list[str] = Field(default_factory=list)
    acknowledges_uncertainty: bool = False

    assessor_rationale: str = Field(default="")

    @property
    def unsupported_claims(self) -> list[str]:
        """Return claims that have no supporting evidence."""

        return [
            claim.claim_text
            for claim in self.claims
            if claim.status == ClaimStatus.UNSUPPORTED
        ]

    @property
    def contradicted_claims(self) -> list[str]:
        """Return claims contradicted by available evidence."""

        return [
            claim.claim_text
            for claim in self.claims
            if claim.status == ClaimStatus.CONTRADICTED
        ]

    @property
    def cited_evidence_ids(self) -> list[str]:
        """Return unique evidence identifiers used by the assessment."""

        identifiers: list[str] = []

        for claim in self.claims:
            for evidence_id in claim.evidence_ids:
                if evidence_id not in identifiers:
                    identifiers.append(evidence_id)

        return identifiers


class IssueProgress(BaseModel):
    """Current learner performance for one material issue."""

    coverage_score: int = Field(default=0, ge=0, le=4)
    reasoning_score: int = Field(default=0, ge=0, le=4)

    evidence_ids: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    numerical_errors: list[str] = Field(default_factory=list)


class TurnRecord(BaseModel):
    """Stored record of one completed committee turn."""

    turn_number: int = Field(ge=1)
    stage: SimulationStage

    question: str = Field(min_length=1)
    learner_answer: str = Field(min_length=1)

    selected_action: NextAction
    assessment: AnswerAssessment


class SimulationState(BaseModel):
    """Explicit state for one simulation session."""

    session_id: str
    case_id: str

    stage: SimulationStage = SimulationStage.BRIEFING
    stage_history: list[SimulationStage] = Field(
        default_factory=lambda: [SimulationStage.BRIEFING]
    )

    turn_number: int = Field(default=0, ge=0)
    maximum_questions: int = Field(ge=3, le=15)

    initial_recommendation: Recommendation | None = None
    final_recommendation: Recommendation | None = None

    issue_progress: dict[str, IssueProgress] = Field(default_factory=dict)

    questions_asked: list[str] = Field(default_factory=list)
    evidence_retrieved: list[str] = Field(default_factory=list)
    turn_records: list[TurnRecord] = Field(default_factory=list)

    unsupported_claims: list[str] = Field(default_factory=list)
    contradicted_claims: list[str] = Field(default_factory=list)
    numerical_errors: list[str] = Field(default_factory=list)

    simulation_complete: bool = False

    @property
    def remaining_questions(self) -> int:
        """Return the number of committee questions still available."""

        return max(self.maximum_questions - self.turn_number, 0)

class DocumentType(str, Enum):
    """Types of documents included in an investment evidence pack."""

    SEC_FILING = "sec_filing"
    EARNINGS_RELEASE = "earnings_release"
    EARNINGS_TRANSCRIPT = "earnings_transcript"
    INVESTOR_PRESENTATION = "investor_presentation"
    XBRL_FACTS = "xbrl_facts"
    MARKET_DATA = "market_data"
    MACRO_DATA = "macro_data"


class FilingMetadata(BaseModel):
    """Metadata identifying a single SEC filing."""

    cik: str = Field(pattern=r"^\d{10}$")
    company_name: str = Field(min_length=1)
    form: str = Field(min_length=1)

    filing_date: str
    report_date: str | None = None

    accession_number: str = Field(
        pattern=r"^\d{10}-\d{2}-\d{6}$"
    )
    primary_document: str = Field(min_length=1)

    archive_url: str
    filing_index_url: str

    @property
    def accession_without_dashes(self) -> str:
        """Return the archive-compatible accession identifier."""

        return self.accession_number.replace("-", "")

class SourceDocument(BaseModel):
    """A frozen source document with traceable provenance."""

    document_id: str = Field(pattern=r"^[a-zA-Z0-9_.-]+$")
    case_id: str = Field(pattern=r"^[a-z0-9_]+$")

    company_name: str = Field(min_length=1)
    document_type: DocumentType

    title: str = Field(min_length=1)
    source_url: str

    publication_date: str
    cutoff_date: str
    retrieved_at_utc: str

    local_path: str
    content_length_bytes: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")

    accession_number: str | None = None
    form_type: str | None = None

    source_metadata: dict[str, str] = Field(default_factory=dict)

    @property
    def cutoff_eligible(self) -> bool:
        """Return whether the document was public by the case cut-off."""

        return self.publication_date <= self.cutoff_date

class ExtractedSection(BaseModel):
    """A section extracted from a frozen source document."""

    section_id: str = Field(pattern=r"^[a-zA-Z0-9_.-]+$")
    document_id: str = Field(pattern=r"^[a-zA-Z0-9_.-]+$")

    item_code: str = Field(pattern=r"^\d+[A-Z]?$")
    title: str = Field(min_length=3)

    text: str = Field(min_length=50)

    source_anchor: str = Field(min_length=1)
    end_anchor: str | None = None
    extraction_method: str = "toc_anchor"

    character_count: int = Field(gt=0)
    word_count: int = Field(gt=0)

    source_metadata: dict[str, str] = Field(default_factory=dict)

class ChunkingConfig(BaseModel):
    """Configuration for deterministic overlapping text chunks."""

    maximum_words: int = Field(
        default=350,
        ge=100,
        le=1_500,
    )
    overlap_words: int = Field(
        default=60,
        ge=0,
        le=500,
    )
    minimum_final_chunk_words: int = Field(
        default=40,
        ge=1,
        le=500,
    )

    @model_validator(mode="after")
    def validate_overlap(self) -> ChunkingConfig:
        if self.overlap_words >= self.maximum_words:
            raise ValueError(
                "Chunk overlap must be smaller than maximum chunk size."
            )

        if (
            self.minimum_final_chunk_words
            > self.maximum_words
        ):
            raise ValueError(
                "Minimum final chunk size cannot exceed "
                "maximum chunk size."
            )

        return self


class EvidenceChunk(BaseModel):
    """One provenance-linked unit used by the retrieval system."""

    chunk_id: str = Field(
        pattern=r"^[a-zA-Z0-9_.-]+$"
    )

    case_id: str = Field(
        pattern=r"^[a-z0-9_]+$"
    )
    document_id: str = Field(
        pattern=r"^[a-zA-Z0-9_.-]+$"
    )
    section_id: str = Field(
        pattern=r"^[a-zA-Z0-9_.-]+$"
    )

    item_code: str = Field(
        pattern=r"^\d+[A-Z]?$"
    )
    section_title: str = Field(
        min_length=3
    )

    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=20)

    word_start: int = Field(ge=0)
    word_end: int = Field(gt=0)
    word_count: int = Field(gt=0)

    source_sha256: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )
    source_anchor: str = Field(min_length=1)

    metadata: dict[str, str] = Field(
        default_factory=dict
    )

    @model_validator(mode="after")
    def validate_word_offsets(self) -> EvidenceChunk:
        if self.word_end <= self.word_start:
            raise ValueError(
                "word_end must be greater than word_start."
            )

        if (
            self.word_end - self.word_start
            != self.word_count
        ):
            raise ValueError(
                "word_count must equal word_end minus word_start."
            )

        return self


class ChunkCollection(BaseModel):
    """Complete reproducible set of chunks for one source document."""

    case_id: str = Field(
        pattern=r"^[a-z0-9_]+$"
    )
    document_id: str = Field(
        pattern=r"^[a-zA-Z0-9_.-]+$"
    )
    source_sha256: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    chunking_method: str = (
        "overlapping_word_windows"
    )
    configuration: ChunkingConfig

    included_items: list[str] = Field(
        min_length=1
    )
    chunks: list[EvidenceChunk] = Field(
        min_length=1
    )

    @model_validator(mode="after")
    def validate_unique_chunk_ids(
        self,
    ) -> ChunkCollection:
        chunk_ids = [
            chunk.chunk_id
            for chunk in self.chunks
        ]

        if len(chunk_ids) != len(
            set(chunk_ids)
        ):
            raise ValueError(
                "Chunk identifiers must be unique."
            )

        return self

class DenseIndexManifest(BaseModel):
    """Reproducibility record for a dense embedding index."""

    case_id: str = Field(
        pattern=r"^[a-z0-9_]+$"
    )
    document_id: str = Field(
        pattern=r"^[a-zA-Z0-9_.-]+$"
    )
    source_sha256: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    model_name: str = Field(min_length=1)
    model_revision: str | None = None
    query_instruction: str

    embedding_dimension: int = Field(gt=0)
    chunk_count: int = Field(gt=0)
    maximum_token_length: int = Field(gt=0)
    normalised_embeddings: bool

    device: str
    torch_version: str
    sentence_transformers_version: str
    created_at_utc: str

    chunks_path: str
    embeddings_path: str
    embeddings_sha256: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    chunk_ids: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_chunk_metadata(
        self,
    ) -> DenseIndexManifest:
        if len(self.chunk_ids) != self.chunk_count:
            raise ValueError(
                "chunk_count must match the number of chunk IDs."
            )

        if len(self.chunk_ids) != len(
            set(self.chunk_ids)
        ):
            raise ValueError(
                "Dense-index chunk IDs must be unique."
            )

        return self
    


class DenseSearchResult(BaseModel):
    """One ranked result returned by dense retrieval."""

    rank: int = Field(ge=1)
    score: float
    chunk: EvidenceChunk

class SparseSearchResult(BaseModel):
    """One ranked result returned by BM25 retrieval."""

    rank: int = Field(ge=1)
    score: float = Field(ge=0)
    chunk: EvidenceChunk


class HybridSearchResult(BaseModel):
    """One result produced by dense and sparse rank fusion."""

    rank: int = Field(ge=1)
    fusion_score: float = Field(gt=0)

    dense_rank: int | None = Field(
        default=None,
        ge=1,
    )
    sparse_rank: int | None = Field(
        default=None,
        ge=1,
    )

    dense_score: float | None = None
    sparse_score: float | None = Field(
        default=None,
        ge=0,
    )

    chunk: EvidenceChunk

class RetrievalGoldQuery(BaseModel):
    """One manually labelled financial retrieval question."""

    query_id: str = Field(
        pattern=r"^[a-z0-9_]+$"
    )
    query: str = Field(min_length=10)

    issue_id: str | None = Field(
        default=None,
        pattern=r"^[a-z0-9_]+$",
    )

    expected_item_codes: list[str] = Field(
        min_length=1
    )

    relevant_chunk_ids: list[str] = Field(
        default_factory=list
    )

    notes: str = ""

    @model_validator(mode="after")
    def validate_relevant_chunks(
        self,
    ) -> RetrievalGoldQuery:
        if len(self.relevant_chunk_ids) != len(
            set(self.relevant_chunk_ids)
        ):
            raise ValueError(
                "Relevant chunk identifiers must be unique."
            )

        return self


class RetrievalGoldDataset(BaseModel):
    """A reproducible set of labelled retrieval questions."""

    dataset_id: str = Field(
        pattern=r"^[a-z0-9_]+$"
    )
    case_id: str = Field(
        pattern=r"^[a-z0-9_]+$"
    )
    document_id: str = Field(
        pattern=r"^[a-zA-Z0-9_.-]+$"
    )

    description: str = Field(min_length=20)
    queries: list[RetrievalGoldQuery] = Field(
        min_length=3
    )

    @model_validator(mode="after")
    def validate_query_ids(
        self,
    ) -> RetrievalGoldDataset:
        query_ids = [
            query.query_id
            for query in self.queries
        ]

        if len(query_ids) != len(
            set(query_ids)
        ):
            raise ValueError(
                "Gold query identifiers must be unique."
            )

        return self


class RetrievalQueryMetrics(BaseModel):
    """Metrics for one query and one retrieval method."""

    query_id: str
    retrieved_chunk_ids: list[str]

    first_relevant_rank: int | None = Field(
        default=None,
        ge=1,
    )

    reciprocal_rank: float = Field(
        ge=0,
        le=1,
    )

    recall_at_1: float = Field(ge=0, le=1)
    recall_at_3: float = Field(ge=0, le=1)
    recall_at_5: float = Field(ge=0, le=1)

    success_at_1: float = Field(ge=0, le=1)
    success_at_3: float = Field(ge=0, le=1)
    success_at_5: float = Field(ge=0, le=1)


class RetrievalEvaluationSummary(BaseModel):
    """Aggregate retrieval results for one method."""

    retriever_name: str
    query_count: int = Field(gt=0)

    mean_reciprocal_rank: float = Field(
        ge=0,
        le=1,
    )

    mean_recall_at_1: float = Field(ge=0, le=1)
    mean_recall_at_3: float = Field(ge=0, le=1)
    mean_recall_at_5: float = Field(ge=0, le=1)

    success_rate_at_1: float = Field(ge=0, le=1)
    success_rate_at_3: float = Field(ge=0, le=1)
    success_rate_at_5: float = Field(ge=0, le=1)

    query_metrics: list[RetrievalQueryMetrics]
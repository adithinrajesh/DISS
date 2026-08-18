from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import streamlit as st
import yaml

from investment_sim.config import Settings
from investment_sim.data.filing_downloader import (
    calculate_sha256,
)
from investment_sim.financials.numerical_service import (
    NumericalVerificationService,
)
from investment_sim.financials.xbrl_facts import (
    FinancialFactSet,
)
from investment_sim.llm.answer_assessor import (
    LearnerAnswerAssessor,
)
from investment_sim.llm.numerical_claim_extractor import (
    NumericalClaimExtractor,
)
from investment_sim.llm.openai_client import (
    OpenAIStructuredClient,
)
from investment_sim.llm.question_generator import (
    PortfolioManagerQuestionGenerator,
)
from investment_sim.retrieval.bm25_index import (
    BM25Index,
)
from investment_sim.retrieval.dense_index import (
    DenseIndex,
)
from investment_sim.retrieval.embedding_model import (
    SentenceTransformerEmbedder,
)
from investment_sim.retrieval.hybrid_service import (
    HybridEvidenceRetriever,
)
from investment_sim.schemas import (
    CaseSpec,
    ChunkCollection,
    DenseIndexManifest,
)
from investment_sim.simulation.orchestrator import (
    InvestmentCommitteeOrchestrator,
)

from UI.shell import (
    apply_product_style,
    render_stage_footer,
    render_stage_nav,
    render_topbar,
)
from UI.stages import (
    render_briefing,
    render_committee,
    render_debrief,
    render_final_recommendation,
    render_initial_recommendation,
)


CASE_ID = "northstar_technology_fy2025"

DOCUMENT_ID = (
    "northstar_technology_fy2025."
    "10k.0000950170-25-100235"
)


@dataclass
class AppBackend:
    """Backend services retained for one UI session."""

    settings: Settings
    case: CaseSpec
    fact_set: FinancialFactSet
    retriever: HybridEvidenceRetriever
    orchestrator: (
        InvestmentCommitteeOrchestrator
    )


def load_json(
    path: Path,
) -> dict:
    payload = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(
        payload,
        dict,
    ):
        raise TypeError(
            f"Expected JSON object: {path}"
        )

    return payload


def load_case(
    path: Path,
) -> CaseSpec:
    payload = yaml.safe_load(
        path.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(
        payload,
        dict,
    ):
        raise TypeError(
            f"Expected YAML object: {path}"
        )

    return CaseSpec.model_validate(
        payload
    )


def load_financial_fact_set(
    *,
    settings: Settings,
) -> FinancialFactSet:
    facts_path = (
        settings.project_root
        / "data"
        / "processed"
        / "financial_facts"
        / "northstar_fy2025.json"
    )

    if not facts_path.exists():
        raise FileNotFoundError(
            "Structured financial facts "
            "were not found: "
            f"{facts_path}"
        )

    return (
        FinancialFactSet
        .model_validate_json(
            facts_path.read_text(
                encoding="utf-8"
            )
        )
    )


def build_retriever(
    *,
    settings: Settings,
) -> HybridEvidenceRetriever:
    manifest_path = (
        settings.project_root
        / "data"
        / "manifests"
        / CASE_ID
        / (
            f"{DOCUMENT_ID}"
            ".dense_index.json"
        )
    )

    manifest = (
        DenseIndexManifest
        .model_validate(
            load_json(
                manifest_path
            )
        )
    )

    chunks_path = (
        settings.project_root
        / manifest.chunks_path
    )
    embeddings_path = (
        settings.project_root
        / manifest.embeddings_path
    )

    if (
        calculate_sha256(
            embeddings_path
        )
        != manifest.embeddings_sha256
    ):
        raise RuntimeError(
            "Embedding checksum mismatch."
        )

    collection = (
        ChunkCollection
        .model_validate(
            load_json(
                chunks_path
            )
        )
    )

    embeddings = np.load(
        embeddings_path,
        allow_pickle=False,
    )

    dense_index = DenseIndex(
        chunks=collection.chunks,
        embeddings=embeddings,
    )

    sparse_index = BM25Index(
        chunks=collection.chunks,
    )

    embedder = (
        SentenceTransformerEmbedder(
            model_name=(
                manifest.model_name
            ),
        )
    )

    return HybridEvidenceRetriever(
        dense_index=dense_index,
        sparse_index=sparse_index,
        embedder=embedder,
        candidate_k=20,
        top_k=5,
    )


def build_backend() -> AppBackend:
    settings = (
        Settings.from_environment()
    )

    case_path = (
        settings.project_root
        / "data"
        / "cases"
        / "microsoft_fy2025.yaml"
    )

    case = load_case(
        case_path
    )

    fact_set = (
        load_financial_fact_set(
            settings=settings
        )
    )

    retriever = build_retriever(
        settings=settings
    )

    llm_client = (
        OpenAIStructuredClient
        .from_environment(
            settings.project_root
        )
    )

    assessor = (
        LearnerAnswerAssessor(
            llm_client=llm_client
        )
    )

    question_generator = (
        PortfolioManagerQuestionGenerator(
            llm_client=llm_client
        )
    )

    numerical_extractor = (
        NumericalClaimExtractor(
            llm_client=llm_client
        )
    )

    numerical_service = (
        NumericalVerificationService(
            extractor=(
                numerical_extractor
            ),
            fact_set=fact_set,
        )
    )

    orchestrator = (
        InvestmentCommitteeOrchestrator(
            case=case,
            retriever=retriever,
            assessor=assessor,
            question_generator=(
                question_generator
            ),
            numerical_service=(
                numerical_service
            ),
        )
    )

    return AppBackend(
        settings=settings,
        case=case,
        fact_set=fact_set,
        retriever=retriever,
        orchestrator=orchestrator,
    )


def get_backend() -> AppBackend:
    if (
        "backend"
        not in st.session_state
    ):
        with st.spinner(
            "Preparing research "
            "environment..."
        ):
            st.session_state.backend = (
                build_backend()
            )

    return st.session_state.backend


def initialise_ui_state() -> None:
    defaults = {
        "ui_stage": "briefing",
        "ui_furthest_stage_index": 0,
        "simulation_state": None,
        "current_prompt": None,
        "messages": [],
        "turn_outcomes": [],
        "debrief": None,
        "session_path": None,
        "debrief_path": None,
    }

    for key, value in (
        defaults.items()
    ):
        if (
            key
            not in st.session_state
        ):
            st.session_state[
                key
            ] = value


def main() -> None:
    st.set_page_config(
        page_title=(
            "Northstar Research"
        ),
        layout="wide",
        initial_sidebar_state=(
            "locked"
        ),
    )

    apply_product_style()
    initialise_ui_state()

    render_topbar()
    render_stage_nav()

    try:
        backend = get_backend()

    except Exception as error:  # noqa: BLE001
        st.error(
            "Northstar could not initialise "
            "the research environment."
        )

        with st.expander(
            "Technical details",
            expanded=True,
        ):
            st.exception(
                error
            )

        st.stop()

    stage = (
        st.session_state.ui_stage
    )

    if stage == "briefing":
        render_briefing(
            backend
        )

    elif stage == "initial":
        render_initial_recommendation(
            backend
        )

    elif stage == "committee":
        render_committee(
            backend
        )

    elif stage == "final":
        render_final_recommendation(
            backend
        )

    elif stage == "debrief":
        render_debrief()

    else:
        st.error(
            f"Unknown UI stage: {stage}"
        )

    render_stage_footer()


if __name__ == "__main__":
    main()

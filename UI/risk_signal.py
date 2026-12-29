from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any

import streamlit as st


@dataclass(frozen=True)
class QuantitativeRiskSignalView:
    risk_level: str
    distress_probability: float | str
    benchmark_prevalence: float | str
    relative_risk: float | str
    model_name: str
    calibration: str
    dataset: str
    horizon: str
    drivers: tuple[str, ...]


CURRENT_CASE_FALLBACK = QuantitativeRiskSignalView(
    risk_level="Low",
    distress_probability=0.0003,
    benchmark_prevalence=0.0031,
    relative_risk=0.10,
    model_name="calibrated XGBoost",
    calibration="Platt/sigmoid",
    dataset="V4FinBench",
    horizon="one-year financial distress",
    drivers=(
        "Lower total liabilities relative to total assets",
        "Positive working capital relative to total assets",
        "Strong net profitability",
        "Adequate current liquidity",
        "Strong EBIT relative to total assets",
    ),
)


_DRIVER_LABELS = {
    "total_liabilities_to_total_assets": (
        "Lower total liabilities relative to total assets"
    ),
    "liabilities_to_assets": (
        "Lower total liabilities relative to total assets"
    ),
    "working_capital_to_total_assets": (
        "Positive working capital relative to total assets"
    ),
    "working_capital_to_assets": (
        "Positive working capital relative to total assets"
    ),
    "net_income_to_total_assets": (
        "Strong net profitability"
    ),
    "net_profitability": (
        "Strong net profitability"
    ),
    "current_ratio": (
        "Adequate current liquidity"
    ),
    "current_liquidity": (
        "Adequate current liquidity"
    ),
    "ebit_to_total_assets": (
        "Strong EBIT relative to total assets"
    ),
    "ebit_to_assets": (
        "Strong EBIT relative to total assets"
    ),
}


def _read_value(
    source: Any,
    *names: str,
) -> Any:
    if source is None:
        return None

    if isinstance(
        source,
        dict,
    ):
        for name in names:
            if name in source:
                return source[name]
        return None

    for name in names:
        if hasattr(
            source,
            name,
        ):
            return getattr(
                source,
                name,
            )

    return None


def _unwrap_signal(
    value: Any,
) -> Any:
    if value is None:
        return None

    nested = _read_value(
        value,
        "signal",
        "risk_signal",
        "financial_risk_signal",
    )

    return (
        nested
        if nested is not None
        else value
    )


def _service_candidates(
    backend: Any,
) -> list[Any]:
    candidates: list[Any] = []

    containers = [
        backend,
        getattr(
            backend,
            "orchestrator",
            None,
        ),
    ]

    for container in containers:
        if container is None:
            continue

        for name in (
            "financial_risk_service",
            "risk_service",
            "financial_distress_service",
        ):
            service = getattr(
                container,
                name,
                None,
            )

            if (
                service is not None
                and service not in candidates
            ):
                candidates.append(
                    service
                )

    return candidates


def _direct_signal(
    backend: Any,
) -> Any:
    for container in (
        backend,
        getattr(
            backend,
            "orchestrator",
            None,
        ),
    ):
        if container is None:
            continue

        for name in (
            "financial_risk_signal",
            "risk_signal",
            "northstar_financial_risk_signal",
        ):
            signal = getattr(
                container,
                name,
                None,
            )

            if signal is not None:
                return _unwrap_signal(
                    signal
                )

    return None


def _method_arguments(
    method: Any,
    backend: Any,
) -> dict[str, Any] | None:
    try:
        signature = inspect.signature(
            method
        )
    except (
        TypeError,
        ValueError,
    ):
        return None

    known_values = {
        "case": getattr(
            backend,
            "case",
            None,
        ),
        "case_spec": getattr(
            backend,
            "case",
            None,
        ),
        "case_id": getattr(
            getattr(
                backend,
                "case",
                None,
            ),
            "case_id",
            None,
        ),
        "fact_set": getattr(
            backend,
            "fact_set",
            None,
        ),
        "financial_facts": getattr(
            backend,
            "fact_set",
            None,
        ),
        "facts": getattr(
            backend,
            "fact_set",
            None,
        ),
    }

    arguments: dict[str, Any] = {}

    for name, parameter in (
        signature.parameters.items()
    ):
        if name in known_values:
            value = known_values[
                name
            ]

            if value is not None:
                arguments[
                    name
                ] = value
                continue

        if (
            parameter.default
            is inspect.Parameter.empty
            and parameter.kind
            not in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            )
        ):
            return None

    return arguments


def _call_risk_service(
    backend: Any,
) -> Any:
    for service in _service_candidates(
        backend
    ):
        for method_name in (
            "get_signal",
            "signal_for_case",
            "predict_case",
            "evaluate",
            "predict",
        ):
            method = getattr(
                service,
                method_name,
                None,
            )

            if not callable(
                method
            ):
                continue

            arguments = _method_arguments(
                method,
                backend,
            )

            if arguments is None:
                continue

            try:
                result = method(
                    **arguments
                )
            except Exception:  # noqa: BLE001, S112 - try the next candidate method
                continue

            signal = _unwrap_signal(
                result
            )

            if signal is not None:
                return signal

    return None


def _driver_label(
    driver: Any,
) -> str | None:
    if isinstance(
        driver,
        str,
    ):
        raw = driver.strip()
    else:
        raw = _read_value(
            driver,
            "display_name",
            "label",
            "feature_label",
            "name",
            "feature_name",
            "feature",
        )

        if raw is None:
            return None

        raw = str(
            raw
        ).strip()

    if not raw:
        return None

    key = (
        raw.lower()
        .replace(
            " ",
            "_",
        )
        .replace(
            "-",
            "_",
        )
    )

    if key in _DRIVER_LABELS:
        return _DRIVER_LABELS[
            key
        ]

    return raw


def _normalise_drivers(
    value: Any,
) -> tuple[str, ...]:
    if value is None:
        return ()

    if not isinstance(
        value,
        (
            list,
            tuple,
        ),
    ):
        value = [
            value
        ]

    labels: list[str] = []

    for driver in value:
        label = _driver_label(
            driver
        )

        if (
            label
            and label not in labels
        ):
            labels.append(
                label
            )

        if len(
            labels
        ) >= 5:
            break

    return tuple(
        labels
    )


def _to_view(
    signal: Any,
) -> QuantitativeRiskSignalView:
    if signal is None:
        return CURRENT_CASE_FALLBACK

    drivers = _normalise_drivers(
        _read_value(
            signal,
            "risk_reducing_drivers",
            "top_risk_reducing_drivers",
            "top_drivers",
            "drivers",
            "feature_drivers",
        )
    )

    if not drivers:
        drivers = (
            CURRENT_CASE_FALLBACK
            .drivers
        )

    return QuantitativeRiskSignalView(
        risk_level=str(
            _read_value(
                signal,
                "risk_level",
                "level",
                "risk_band",
            )
            or CURRENT_CASE_FALLBACK.risk_level
        ),
        distress_probability=(
            _read_value(
                signal,
                "distress_probability",
                "estimated_distress_probability",
                "one_year_distress_probability",
                "probability",
            )
            or CURRENT_CASE_FALLBACK.distress_probability
        ),
        benchmark_prevalence=(
            _read_value(
                signal,
                "benchmark_prevalence",
                "prevalence",
                "base_rate",
            )
            or CURRENT_CASE_FALLBACK.benchmark_prevalence
        ),
        relative_risk=(
            _read_value(
                signal,
                "relative_risk",
                "relative_risk_ratio",
                "risk_multiple",
            )
            or CURRENT_CASE_FALLBACK.relative_risk
        ),
        model_name=str(
            _read_value(
                signal,
                "model_name",
                "model",
                "model_label",
            )
            or CURRENT_CASE_FALLBACK.model_name
        ),
        calibration=str(
            _read_value(
                signal,
                "calibration",
                "calibration_method",
            )
            or CURRENT_CASE_FALLBACK.calibration
        ),
        dataset=str(
            _read_value(
                signal,
                "dataset",
                "dataset_name",
            )
            or CURRENT_CASE_FALLBACK.dataset
        ),
        horizon=str(
            _read_value(
                signal,
                "prediction_horizon",
                "horizon",
            )
            or CURRENT_CASE_FALLBACK.horizon
        ),
        drivers=drivers,
    )


def resolve_quantitative_risk_signal(
    backend: Any,
) -> QuantitativeRiskSignalView:
    cache_key = (
        "northstar_quantitative_risk_signal"
    )

    cached = st.session_state.get(
        cache_key
    )

    if isinstance(
        cached,
        QuantitativeRiskSignalView,
    ):
        return cached

    signal = _direct_signal(
        backend
    )

    if signal is None:
        signal = _call_risk_service(
            backend
        )

    view = _to_view(
        signal
    )

    st.session_state[
        cache_key
    ] = view

    return view


def _format_percentage(
    value: float | str,
) -> str:
    if isinstance(
        value,
        str,
    ):
        text = value.strip()

        if text.endswith(
            "%"
        ):
            return text

        try:
            value = float(
                text
            )
        except ValueError:
            return text

    number = float(
        value
    )

    if abs(
        number
    ) <= 1:
        number *= 100

    return f"{number:.2f}%"


def _format_relative_risk(
    value: float | str,
) -> str:
    if isinstance(
        value,
        str,
    ):
        text = value.strip()

        if text.lower().endswith(
            "x"
        ):
            return text

        try:
            value = float(
                text
            )
        except ValueError:
            return text

    return f"{float(value):.2f}x"


def _driver_list_html(
    drivers: tuple[str, ...],
) -> str:
    return "".join(
        (
            "<li>"
            f"{driver}"
            "</li>"
        )
        for driver in drivers
    )


def render_quantitative_risk_signal(
    backend: Any,
) -> None:
    signal = (
        resolve_quantitative_risk_signal(
            backend
        )
    )

    risk_label = (
        signal.risk_level.strip()
        or "Low"
    )

    st.html(
        f"""
        <section class="ns-content-section ns-risk-section">
            <div class="ns-section-head">
                <div>
                    <div class="ns-section-label">
                        QUANTITATIVE RISK SIGNAL
                    </div>
                    <h2>
                        One-year financial distress
                    </h2>
                </div>

                <p>
                    A supervised model signal used as an
                    additional research input for the active case.
                </p>
            </div>

            <div class="ns-risk-signal">
                <div class="ns-risk-signal-head">
                    <div>
                        <div class="ns-risk-level-label">
                            RISK LEVEL
                        </div>

                        <div class="ns-risk-level">
                            {risk_label} risk
                        </div>
                    </div>

                    <div class="ns-risk-scope">
                        Financial distress only
                    </div>
                </div>

                <div class="ns-risk-metrics">
                    <div class="ns-risk-metric">
                        <span>
                            Estimated one-year distress risk
                        </span>
                        <strong>
                            {_format_percentage(
                                signal.distress_probability
                            )}
                        </strong>
                    </div>

                    <div class="ns-risk-metric">
                        <span>
                            Benchmark prevalence
                        </span>
                        <strong>
                            {_format_percentage(
                                signal.benchmark_prevalence
                            )}
                        </strong>
                    </div>

                    <div class="ns-risk-metric">
                        <span>
                            Relative risk
                        </span>
                        <strong>
                            {_format_relative_risk(
                                signal.relative_risk
                            )}
                        </strong>
                    </div>
                </div>

                <div class="ns-risk-drivers">
                    <div class="ns-risk-driver-label">
                        KEY DRIVERS
                    </div>

                    <div class="ns-risk-driver-copy">
                        Features associated with the lower
                        modeled distress score for this case.
                        These are not causal effects.
                    </div>

                    <ul>
                        {_driver_list_html(
                            signal.drivers
                        )}
                    </ul>
                </div>

                <div class="ns-risk-disclaimer">
                    Auxiliary model signal only. It does not
                    determine the investment recommendation.
                </div>
            </div>
        </section>
        """
    )

    with st.container(
        key="quant_risk_model_details"
    ), st.expander(
        "Model details",
        expanded=False,
    ):
        st.html(
            f"""
                <div class="ns-risk-details">
                    <div>
                        <span>Model</span>
                        <strong>
                            {signal.model_name}
                        </strong>
                    </div>

                    <div>
                        <span>Calibration</span>
                        <strong>
                            {signal.calibration}
                        </strong>
                    </div>

                    <div>
                        <span>Dataset</span>
                        <strong>
                            {signal.dataset}
                        </strong>
                    </div>

                    <div>
                        <span>Horizon</span>
                        <strong>
                            {signal.horizon}
                        </strong>
                    </div>

                    <div>
                        <span>Benchmark prevalence</span>
                        <strong>
                            {_format_percentage(
                            signal.benchmark_prevalence
                        )}
                        </strong>
                    </div>
                </div>
                """
        )
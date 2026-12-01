import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Literal, Protocol

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationError,
    field_validator,
    model_validator,
)

from academic_kg.models import (
    EntityType,
    Finding,
    PaperRecord,
    ResearchExtraction,
    StrictModel,
)


APPROVED_NODE_LABELS = (
    "Paper",
    *(entity_type.value for entity_type in EntityType),
    "Finding",
    "EvidenceSpan",
    "ExtractionRun",
)
APPROVED_RELATION_SIGNATURES = {
    "EXTRACTED": frozenset({("ExtractionRun", "Paper")}),
    "ACCEPTED": frozenset(
        {
            ("ExtractionRun", "ResearchProblem"),
            ("ExtractionRun", "Method"),
            ("ExtractionRun", "Dataset"),
            ("ExtractionRun", "Metric"),
            ("ExtractionRun", "Finding"),
        }
    ),
    "SUPPORTED_BY": frozenset(
        {
            ("ResearchProblem", "EvidenceSpan"),
            ("Method", "EvidenceSpan"),
            ("Dataset", "EvidenceSpan"),
            ("Metric", "EvidenceSpan"),
            ("Finding", "EvidenceSpan"),
        }
    ),
    "INVESTIGATES": frozenset({("Paper", "ResearchProblem")}),
    "USES_METHOD": frozenset({("Paper", "Method")}),
    "EVALUATED_ON": frozenset({("Paper", "Dataset")}),
    "USES_METRIC": frozenset({("Paper", "Metric")}),
    "REPORTS": frozenset({("Paper", "Finding")}),
    "HAS_METRIC": frozenset({("Finding", "Metric")}),
    "COMPARES_WITH": frozenset({("Finding", "Method")}),
}
APPROVED_RELATION_TYPES = tuple(APPROVED_RELATION_SIGNATURES)
_TRACE_JSON_MAX_BYTES = 1_000_000
_TRACE_JSON_MAX_DEPTH = 64
_TRACE_JSON_MAX_NODES = 10_000
_PUBLIC_DATETIME_RE = re.compile(
    r"^(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})"
    r"T(?P<hour>\d{2}):(?P<minute>\d{2}):(?P<second>\d{2})"
    r"(?P<microsecond>\.\d{6})?"
    r"(?:(?P<z>Z)|(?P<offset_sign>[+-])"
    r"(?P<offset_hour>\d{2}):(?P<offset_minute>\d{2})"
    r"(?::(?P<offset_second>\d{2})"
    r"(?P<offset_microsecond>\.\d{6})?)?)?$"
)


def serialize_public_decimal(value: Decimal) -> str:
    """Return the exact decimal spelling emitted by graph projection."""
    return str(value)


def serialize_public_datetime(value: datetime) -> str:
    """Return a lossless ISO spelling shared by projection and validation."""
    if not isinstance(value, datetime):
        raise ValueError("timestamp source must be a datetime")
    serialized = value.isoformat()
    if value.utcoffset() == timedelta(0) and serialized.endswith("+00:00"):
        return f"{serialized[:-6]}Z"
    return serialized


def _parse_public_datetime(value: str) -> datetime:
    match = _PUBLIC_DATETIME_RE.fullmatch(value)
    if match is None:
        raise ValueError("timestamp must use projected ISO syntax")
    parts = match.groupdict()
    zone = None
    if parts["z"] is not None:
        zone = timezone.utc
    elif parts["offset_sign"] is not None:
        offset = timedelta(
            hours=int(parts["offset_hour"]),
            minutes=int(parts["offset_minute"]),
            seconds=int(parts["offset_second"] or 0),
            microseconds=int((parts["offset_microsecond"] or ".0")[1:]),
        )
        if parts["offset_sign"] == "-":
            offset = -offset
        zone = timezone(offset)
    return datetime(
        year=int(parts["year"]),
        month=int(parts["month"]),
        day=int(parts["day"]),
        hour=int(parts["hour"]),
        minute=int(parts["minute"]),
        second=int(parts["second"]),
        microsecond=int((parts["microsecond"] or ".0")[1:]),
        tzinfo=zone,
    )


def _validate_json_tree(value: object) -> None:
    stack: list[tuple[object, int]] = [
        (value, 1 if isinstance(value, (dict, list)) else 0)
    ]
    visited = 0
    while stack:
        item, depth = stack.pop()
        visited += 1
        if visited > _TRACE_JSON_MAX_NODES:
            raise ValueError("trace JSON contains too many values")
        if depth > _TRACE_JSON_MAX_DEPTH:
            raise ValueError("trace JSON is nested too deeply")
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError("non-finite JSON number")
        if type(item) is list:
            stack.extend(
                (
                    child,
                    depth + 1 if isinstance(child, (dict, list)) else depth,
                )
                for child in item
            )
        elif type(item) is dict:
            if any(type(key) is not str for key in item):
                raise ValueError("trace data must have string object keys")
            stack.extend(
                (
                    child,
                    depth + 1 if isinstance(child, (dict, list)) else depth,
                )
                for child in item.values()
            )
        elif item is not None and type(item) not in (str, bool, int, float):
            raise ValueError("trace data must be JSON-compatible")


def _preflight_json_text(value: str) -> None:
    if len(value.encode("utf-8")) > _TRACE_JSON_MAX_BYTES:
        raise ValueError("trace JSON is too large")

    depth = 0
    in_string = False
    escaped = False
    for character in value:
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character in "[{":
            depth += 1
            if depth > _TRACE_JSON_MAX_DEPTH:
                raise ValueError("trace JSON is nested too deeply")
        elif character in "]}":
            depth -= 1
            if depth < 0:
                raise ValueError("trace JSON has unbalanced delimiters")
    if depth != 0:
        raise ValueError("trace JSON has unbalanced delimiters")


def serialize_public_trace_json(value: object) -> str:
    """Serialize trace data with the exact projection JSON policy."""
    _validate_json_tree(value)
    serialized = json.dumps(value, sort_keys=True)
    _preflight_json_text(serialized)
    return serialized


class _StrictPublicProperties(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )


class _PaperPublicProperties(_StrictPublicProperties):
    paper_id: str
    title: str
    abstract: str
    source: str
    doi: str | None = None
    year: int | None = None
    source_url: str | None = None


class _ResearchProblemPublicProperties(_StrictPublicProperties):
    entity_type: Literal["ResearchProblem"]
    canonical_name: str


class _MethodPublicProperties(_StrictPublicProperties):
    entity_type: Literal["Method"]
    canonical_name: str


class _DatasetPublicProperties(_StrictPublicProperties):
    entity_type: Literal["Dataset"]
    canonical_name: str


class _MetricPublicProperties(_StrictPublicProperties):
    entity_type: Literal["Metric"]
    canonical_name: str


class _FindingPublicProperties(_StrictPublicProperties):
    paper_id: str
    finding_id: str
    claim_text: str
    confidence: float
    run_id: str
    direction: Literal[
        "increase",
        "decrease",
        "outperforms",
        "equivalent",
        "mixed",
        "not_reported",
    ] | None = None
    value: str | None = None
    unit: str | None = None
    compared_with: str | None = None
    metric_id: str | None = None

    @field_validator("confidence", mode="before")
    @classmethod
    def confidence_is_a_projected_float(cls, value: object) -> object:
        if type(value) is not float:
            raise ValueError("confidence must be a float")
        return value

    @field_validator("confidence")
    @classmethod
    def confidence_is_a_probability(cls, value: float) -> float:
        if not 0 <= value <= 1:
            raise ValueError("confidence must be between 0 and 1")
        return value

    @field_validator("value")
    @classmethod
    def value_is_a_finite_decimal_string(cls, value: str | None) -> str | None:
        if value is None:
            return value
        try:
            decimal_value = Decimal(value)
        except (InvalidOperation, ValueError, OverflowError) as exc:
            raise ValueError("value must be a decimal string") from exc
        if not decimal_value.is_finite():
            raise ValueError("value must be finite")
        if serialize_public_decimal(decimal_value) != value:
            raise ValueError("value must use the canonical projected spelling")
        return value


class _EvidenceSpanPublicProperties(_StrictPublicProperties):
    paper_id: str
    run_id: str
    sentence_text: str
    sentence_index: int
    start_char: int
    end_char: int

    @model_validator(mode="after")
    def offsets_are_valid(self) -> "_EvidenceSpanPublicProperties":
        if self.sentence_index < 0:
            raise ValueError("sentence_index must be nonnegative")
        if self.start_char < 0:
            raise ValueError("start_char must be nonnegative")
        if self.end_char <= self.start_char:
            raise ValueError("end_char must be greater than start_char")
        return self


class _RejectedAssertionTrace(_StrictPublicProperties):
    paper_id: str
    raw_item: dict[str, JsonValue]
    reason_code: str
    reason_detail: str
    run_id: str


def _loads_strict_json(value: str) -> JsonValue:
    def reject_constant(token: str) -> None:
        raise ValueError(f"non-finite JSON number: {token}")

    def reject_duplicate_keys(
        pairs: list[tuple[str, JsonValue]],
    ) -> dict[str, JsonValue]:
        result: dict[str, JsonValue] = {}
        for key, child in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = child
        return result

    _preflight_json_text(value)
    parsed = json.loads(
        value,
        parse_constant=reject_constant,
        object_pairs_hook=reject_duplicate_keys,
    )
    _validate_json_tree(parsed)
    if serialize_public_trace_json(parsed) != value:
        raise ValueError("trace JSON must use canonical projection serialization")
    return parsed


class _ExtractionRunPublicProperties(_StrictPublicProperties):
    paper_id: str
    run_id: str
    mode: Literal["rule", "unconstrained_llm", "ontology_llm", "mock"]
    model: str
    prompt_version: str
    ontology_version: str
    schema_version: str
    started_at: str
    completed_at: str
    accepted_count: int = Field(ge=0)
    rejected_count: int = Field(ge=0)

    @field_validator("started_at", "completed_at")
    @classmethod
    def timestamp_is_an_iso_datetime(cls, value: str) -> str:
        try:
            parsed = _parse_public_datetime(value)
        except (ValueError, OverflowError) as exc:
            raise ValueError("timestamp must be an ISO datetime") from exc
        if serialize_public_datetime(parsed) != value:
            raise ValueError("timestamp must use the canonical projected spelling")
        return value


@dataclass(frozen=True)
class PublicNodePropertySchema:
    required: frozenset[str]
    optional: frozenset[str]
    model: type[_StrictPublicProperties]


def _public_property_schema(
    model: type[_StrictPublicProperties],
) -> PublicNodePropertySchema:
    required = frozenset(
        name
        for name, field in model.model_fields.items()
        if field.is_required()
    )
    return PublicNodePropertySchema(
        required=required,
        optional=frozenset(model.model_fields) - required,
        model=model,
    )


PUBLIC_NODE_PROPERTY_SCHEMAS = {
    "Paper": _public_property_schema(
        _PaperPublicProperties,
    ),
    "ResearchProblem": _public_property_schema(
        _ResearchProblemPublicProperties,
    ),
    "Method": _public_property_schema(
        _MethodPublicProperties,
    ),
    "Dataset": _public_property_schema(
        _DatasetPublicProperties,
    ),
    "Metric": _public_property_schema(
        _MetricPublicProperties,
    ),
    "Finding": _public_property_schema(
        _FindingPublicProperties,
    ),
    "EvidenceSpan": _public_property_schema(
        _EvidenceSpanPublicProperties,
    ),
    "ExtractionRun": _public_property_schema(
        _ExtractionRunPublicProperties,
    ),
}
PUBLIC_EDGE_PROPERTIES = {
    relation: frozenset() for relation in APPROVED_RELATION_TYPES
}


def materialize_public_node_properties(
    label: str,
    stored_properties: dict[str, object],
) -> dict[str, JsonValue] | None:
    schema = PUBLIC_NODE_PROPERTY_SCHEMAS[label]
    if any(
        key not in stored_properties or stored_properties[key] is None
        for key in schema.required
    ):
        return None
    public_properties = {
        **{
            key: stored_properties[key]
            for key in schema.required
        },
        **{
            key: stored_properties.get(key)
            for key in schema.optional
        },
    }
    try:
        validated = schema.model.model_validate(public_properties)
    except ValidationError:
        return None
    return validated.model_dump(mode="json")


class GraphNode(StrictModel):
    id: str
    label: str
    properties: dict[str, JsonValue]


class GraphEdge(StrictModel):
    source: str
    relation: str
    target: str
    properties: dict[str, JsonValue] = {}


class GraphSlice(StrictModel):
    nodes: list[GraphNode] = []
    edges: list[GraphEdge] = []


def repository_node_id(
    paper_id: str,
    run_id: str,
    label: str,
    projection_id: str,
) -> str:
    """Map public projection IDs to stable, provenance-safe storage IDs."""
    if label == "Paper":
        return projection_id
    if label == "ExtractionRun":
        return projection_id
    if label in {entity_type.value for entity_type in EntityType}:
        return projection_id
    return f"{paper_id}|run:{run_id}|{projection_id}"


def relation_signature_is_approved(
    relation: str,
    source_label: str,
    target_label: str,
) -> bool:
    return (
        source_label,
        target_label,
    ) in APPROVED_RELATION_SIGNATURES.get(relation, frozenset())


class GraphRepository(Protocol):
    def health(self) -> bool: ...

    def save_papers(self, papers: list[PaperRecord]) -> None: ...

    def upsert(self, paper: PaperRecord, extraction: ResearchExtraction) -> None: ...

    def list_papers(self) -> list[PaperRecord]: ...

    def get_run(self, run_id: str) -> list[ResearchExtraction]: ...

    def graph_slice(
        self,
        paper_ids: list[str] | None,
        entity_types: list[EntityType] | None,
        min_confidence: float,
        limit: int,
    ) -> GraphSlice: ...

    def findings_for_paper(self, paper_id: str) -> list[Finding]: ...

    def close(self) -> None: ...

from academic_kg.models import Direction, EntityType


ONTOLOGY_VERSION = "1.0.0"
SCHEMA_VERSION = "1.0.0"

ENTITY_COLLECTIONS = {
    EntityType.RESEARCH_PROBLEM: "research_problems",
    EntityType.METHOD: "methods",
    EntityType.DATASET: "datasets",
    EntityType.METRIC: "metrics",
}


def parse_entity_type(value: str) -> EntityType | None:
    try:
        return EntityType(value)
    except ValueError:
        return None


def parse_direction(value: str | None) -> Direction | None:
    if value is None:
        return None
    try:
        return Direction(value)
    except ValueError:
        return None


def validate_entity_reference(
    reference: str | None,
    expected_type: EntityType,
    accepted_entity_types: dict[str, EntityType],
) -> str | None:
    if reference is None:
        return None
    actual_type = accepted_entity_types.get(reference)
    if actual_type is None:
        return f"{reference!r} does not identify an accepted entity"
    if actual_type is not expected_type:
        return (
            f"{reference!r} identifies {actual_type.value}, "
            f"not {expected_type.value}"
        )
    return None

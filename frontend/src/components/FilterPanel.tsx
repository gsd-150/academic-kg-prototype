import { useMemo } from "react";

import type {
  EntityType,
  ExtractionMode,
  GraphFilters,
  Paper,
} from "../types";

const ENTITY_TYPES: EntityType[] = [
  "ResearchProblem",
  "Method",
  "Dataset",
  "Metric",
];

const ENTITY_LABELS: Record<EntityType, string> = {
  ResearchProblem: "Research problem",
  Method: "Method",
  Dataset: "Dataset",
  Metric: "Metric",
};

const EXTRACTION_MODES: Array<{
  mode: ExtractionMode;
  label: string;
}> = [
  { mode: "mock", label: "Mock" },
  { mode: "rule", label: "Rule" },
  { mode: "ontology_llm", label: "Ontology LLM" },
  { mode: "unconstrained_llm", label: "Unconstrained LLM" },
];

interface FilterPanelProps {
  papers: Paper[];
  filters: GraphFilters;
  onChange: (filters: GraphFilters) => void;
}

export default function FilterPanel({
  papers,
  filters,
  onChange,
}: FilterPanelProps) {
  const years = useMemo(
    () =>
      Array.from(
        new Set(
          papers
            .map((paper) => paper.year)
            .filter((year): year is number => year !== null),
        ),
      ).sort((first, second) => second - first),
    [papers],
  );
  const visiblePapers = useMemo(() => {
    const query = filters.paperSearch.trim().toLocaleLowerCase();
    if (!query) {
      return papers;
    }
    return papers.filter((paper) =>
      `${paper.title} ${paper.paper_id} ${paper.year ?? ""}`
        .toLocaleLowerCase()
        .includes(query),
    );
  }, [filters.paperSearch, papers]);

  function togglePaper(paperId: string) {
    const paperIds = filters.paperIds.includes(paperId)
      ? filters.paperIds.filter((id) => id !== paperId)
      : [...filters.paperIds, paperId];
    onChange({ ...filters, paperIds });
  }

  function toggleEntityType(entityType: EntityType) {
    const entityTypes = filters.entityTypes.includes(entityType)
      ? filters.entityTypes.filter((type) => type !== entityType)
      : [...filters.entityTypes, entityType];
    onChange({ ...filters, entityTypes });
  }

  function toggleExtractionMode(mode: ExtractionMode) {
    const extractionModes = filters.extractionModes.includes(mode)
      ? filters.extractionModes.filter((item) => item !== mode)
      : [...filters.extractionModes, mode];
    onChange({ ...filters, extractionModes });
  }

  return (
    <aside className="panel filter-panel" aria-labelledby="filters-heading">
      <div className="panel-heading">
        <div>
          <p className="eyebrow">Refine the view</p>
          <h2 id="filters-heading">Graph filters</h2>
        </div>
        <button
          className="text-button"
          type="button"
          onClick={() =>
            onChange({
              paperIds: [],
              entityTypes: [],
              extractionModes: [],
              minConfidence: 0,
              paperSearch: "",
              year: null,
            })
          }
        >
          Reset
        </button>
      </div>

      <label className="field-label" htmlFor="paper-search">
        Find a paper
      </label>
      <input
        id="paper-search"
        type="search"
        value={filters.paperSearch}
        onChange={(event) =>
          onChange({ ...filters, paperSearch: event.target.value })
        }
        placeholder="Title, ID, or year"
      />

      <label className="field-label" htmlFor="paper-year">
        Publication year
      </label>
      <select
        id="paper-year"
        className="filter-select"
        value={filters.year ?? ""}
        onChange={(event) =>
          onChange({
            ...filters,
            year: event.target.value ? Number(event.target.value) : null,
          })
        }
      >
        <option value="">All years</option>
        {years.map((year) => (
          <option value={year} key={year}>
            {year}
          </option>
        ))}
      </select>

      <fieldset>
        <legend>Papers</legend>
        {papers.length === 0 ? (
          <p className="muted-copy">No papers loaded.</p>
        ) : visiblePapers.length === 0 ? (
          <p className="muted-copy">No matching papers.</p>
        ) : (
          <div className="check-list paper-check-list">
            {visiblePapers.map((paper) => (
              <label key={paper.paper_id} className="check-row">
                <input
                  type="checkbox"
                  checked={filters.paperIds.includes(paper.paper_id)}
                  onChange={() => togglePaper(paper.paper_id)}
                />
                <span>
                  <strong>{paper.title}</strong>
                  <small>
                    {paper.year ?? "Year unavailable"} · {paper.paper_id}
                  </small>
                </span>
              </label>
            ))}
          </div>
        )}
      </fieldset>

      <fieldset>
        <legend>Entity types</legend>
        <div className="check-list">
          {ENTITY_TYPES.map((entityType) => (
            <label key={entityType} className="check-row compact">
              <input
                type="checkbox"
                checked={filters.entityTypes.includes(entityType)}
                onChange={() => toggleEntityType(entityType)}
              />
              <span>{ENTITY_LABELS[entityType]}</span>
            </label>
          ))}
        </div>
      </fieldset>

      <fieldset>
        <legend>Extraction modes</legend>
        <div className="check-list">
          {EXTRACTION_MODES.map(({ mode, label }) => (
            <label key={mode} className="check-row compact">
              <input
                type="checkbox"
                checked={filters.extractionModes.includes(mode)}
                onChange={() => toggleExtractionMode(mode)}
              />
              <span>{label}</span>
            </label>
          ))}
        </div>
      </fieldset>

      <div className="range-field">
        <label htmlFor="confidence-filter">
          Minimum finding confidence
          <output htmlFor="confidence-filter">
            {Math.round(filters.minConfidence * 100)}%
          </output>
        </label>
        <input
          id="confidence-filter"
          type="range"
          min="0"
          max="1"
          step="0.05"
          value={filters.minConfidence}
          onChange={(event) =>
            onChange({
              ...filters,
              minConfidence: Number(event.target.value),
            })
          }
        />
      </div>
    </aside>
  );
}

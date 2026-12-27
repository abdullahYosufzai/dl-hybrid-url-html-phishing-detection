import { useEffect, useRef, useState } from "react";

const API_URL = (import.meta.env.VITE_API_URL || "http://127.0.0.1:8000")
  .replace(/\/+$/, "");

function chartPath(values, min, max) {
  const left = 35;
  const top = 12;
  const width = 270;
  const height = 94;
  return values
    .map((value, index) => {
      const x = left + (values.length > 1 ? index / (values.length - 1) : 0.5) * width;
      const y = top + height - ((value - min) / (max - min)) * height;
      return `${index === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
}

function LineChart({ title, train, validation, min, max, epochs, percent = false }) {
  const trainPath = chartPath(train, min, max);
  const validationPath = chartPath(validation, min, max);
  const yLabel = (value) => (percent ? `${Math.round(value * 100)}%` : value.toFixed(2));

  return (
    <div className="details-chart-card">
      <h4>{title}</h4>
      <svg
        aria-label={`${title}: training and validation over ${epochs} ${epochs === 1 ? "epoch" : "epochs"}`}
        className="details-line-chart"
        role="img"
        viewBox="0 0 330 138"
      >
        {[0, 0.5, 1].map((fraction) => {
          const y = 12 + fraction * 94;
          const value = max - fraction * (max - min);
          return (
            <g key={fraction}>
              <line x1="35" x2="305" y1={y} y2={y} className="chart-grid-line" />
              <text x="29" y={y + 3} textAnchor="end" className="chart-axis-label">
                {yLabel(value)}
              </text>
            </g>
          );
        })}
        <line x1="35" x2="305" y1="106" y2="106" className="chart-axis-line" />
        <path d={trainPath} className="chart-train-line" />
        <path d={validationPath} className="chart-validation-line" />
        <text x="35" y="124" className="chart-axis-label">1</text>
        <text x="305" y="124" textAnchor="end" className="chart-axis-label">
          {epochs} {epochs === 1 ? "epoch" : "epochs"}
        </text>
      </svg>
      <div className="chart-legend">
        <span><i className="legend-train" />Training</span>
        <span><i className="legend-validation" />Validation</span>
      </div>
    </div>
  );
}

function ConfusionMatrix({ matrix, testSamples }) {
  const cells = [
    { value: matrix[0][0].toLocaleString(), caption: "True legitimate", tone: "matrix-correct" },
    { value: matrix[0][1].toLocaleString(), caption: "False phishing alert", tone: "matrix-error" },
    { value: matrix[1][0].toLocaleString(), caption: "Missed phishing", tone: "matrix-error" },
    { value: matrix[1][1].toLocaleString(), caption: "True phishing", tone: "matrix-correct-strong" },
  ];

  return (
    <div className="details-chart-card">
      <h4>Confusion matrix <span>Test set · {testSamples.toLocaleString()} samples</span></h4>
      <div className="matrix-layout">
        <span className="matrix-y-label">Actual</span>
        <div className="matrix-content">
          <div className="matrix-column-labels">
            <span>Predicted legitimate</span>
            <span>Predicted phishing</span>
          </div>
          <div className="matrix-grid">
            {cells.map((cell) => (
              <div className={`matrix-cell ${cell.tone}`} key={cell.caption}>
                <strong>{cell.value}</strong>
                <span>{cell.caption}</span>
              </div>
            ))}
          </div>
          <div className="matrix-row-labels">
            <span>Legitimate</span>
            <span>Phishing</span>
          </div>
        </div>
      </div>
      <p className="matrix-footnote">Rows are actual classes; columns are model predictions.</p>
    </div>
  );
}

function DatasetCoverageCard({ dataset }) {
  const sources = Object.entries(dataset.source_distribution);
  const sourceTotal = dataset.total_rows;
  const htmlPercent = (dataset.readable_html_rows / sourceTotal) * 100;
  return (
    <div className="details-chart-card">
      <h4>Dataset source coverage</h4>
      <div className="coverage-html-summary">
        <strong>{dataset.readable_html_rows.toLocaleString()} rows contain readable HTML</strong>
        <span>{htmlPercent.toFixed(2)}% of the recovered dataset</span>
        <div className="coverage-track" aria-hidden="true">
          <span style={{ width: `${htmlPercent}%` }} />
        </div>
      </div>
      <div className="source-count-list">
        {sources.map(([source, count]) => (
          <div key={source}>
            <span>{source}</span>
            <strong>{count.toLocaleString()}</strong>
            <small>{((count / sourceTotal) * 100).toFixed(1)}%</small>
          </div>
        ))}
      </div>
      <p className="details-chart-note">
        Aggregate test metrics mostly reflect URL-only samples; HTML-present
        subgroup results have not been calculated.
      </p>
    </div>
  );
}

function ClassDistributionChart({ splits }) {
  const barX = 80;
  const barWidth = 175;

  return (
    <div className="details-chart-card">
      <h4>Class distribution <span>Counts by split</span></h4>
      <svg
        aria-label="Legitimate and phishing sample counts by dataset split"
        className="details-class-chart"
        role="img"
        viewBox="0 0 340 152"
      >
        {splits.map((split, index) => {
          const y = 42 + index * 34;
          const total = split.class_distribution.legitimate + split.class_distribution.phishing;
          const legitimateWidth = (split.class_distribution.legitimate / total) * barWidth;
          const phishingWidth = barWidth - legitimateWidth;
          return (
            <g key={split.name}>
              <text x="0" y={y + 11} className="chart-row-label">{split.name}</text>
              <rect x={barX} y={y} width={barWidth} height="16" rx="5" className="class-bar-background" />
              <path
                d={`M${barX + 5},${y} H${barX + legitimateWidth} V${y + 16} H${barX + 5} Q${barX},${y + 16} ${barX},${y + 11} V${y + 5} Q${barX},${y} ${barX + 5},${y} Z`}
                className="class-bar-legitimate"
              />
              <path
                d={`M${barX + legitimateWidth},${y} H${barX + barWidth - 5} Q${barX + barWidth},${y} ${barX + barWidth},${y + 5} V${y + 11} Q${barX + barWidth},${y + 16} ${barX + barWidth - 5},${y + 16} H${barX + legitimateWidth} Z`}
                className="class-bar-phishing"
              />
              <text x="264" y={y + 11} className="chart-count-label">
                {split.class_distribution.legitimate.toLocaleString()} / {split.class_distribution.phishing.toLocaleString()}
              </text>
            </g>
          );
        })}
      </svg>
      <div className="chart-legend">
        <span><i className="legend-legitimate" />Legitimate</span>
        <span><i className="legend-phishing" />Phishing</span>
      </div>
      <p className="details-chart-note">Each bar is normalized within its split. Labels show class counts.</p>
    </div>
  );
}

function SplitSizeChart({ splits, total }) {
  const baseline = 112;
  const chartHeight = 75;
  const maxValue = Math.max(...splits.map((split) => split.rows));
  const positions = [86, 169, 252];

  return (
    <div className="details-chart-card">
      <h4>Dataset split sizes <span>{total.toLocaleString()} total</span></h4>
      <svg
        aria-label={splits.map((split) => `${split.name} ${split.rows.toLocaleString()}`).join("; ")}
        className="details-split-chart"
        role="img"
        viewBox="0 0 340 145"
      >
        {[0, 0.5, 1].map((fraction) => {
          const y = baseline - fraction * chartHeight;
          return <line key={fraction} x1="42" x2="312" y1={y} y2={y} className="chart-grid-line" />;
        })}
        <line x1="42" x2="312" y1={baseline} y2={baseline} className="chart-axis-line" />
        {splits.map((split, index) => {
          const height = (split.rows / maxValue) * chartHeight;
          const x = positions[index];
          return (
            <g key={split.name}>
              <rect
                x={x}
                y={baseline - height}
                width="38"
                height={height}
                rx="5"
                className={`split-bar split-bar-${index}`}
              />
              <text x={x + 19} y={baseline - height - 7} textAnchor="middle" className="chart-count-label">
                {split.rows.toLocaleString()}
              </text>
              <text x={x + 19} y="128" textAnchor="middle" className="chart-axis-label">
                {split.name}
              </text>
            </g>
          );
        })}
      </svg>
      <p className="details-chart-note">Sample counts in each dataset split.</p>
    </div>
  );
}

function SampleTableRows({ expanded, onToggle, row }) {
  const label = row.label_name || (row.label === 1 ? "Phishing" : "Legitimate");
  const detailsId = `sample-details-${encodeURIComponent(row.url)}`;

  return (
    <>
      <tr>
        <td>
          <button
            aria-controls={detailsId}
            aria-expanded={expanded}
            aria-label={`${expanded ? "Hide" : "View"} full URL for ${row.url}`}
            className="sample-cell-button sample-url-button"
            onClick={onToggle}
            title={row.url}
            type="button"
          >
            <span>{row.url}</span>
            <small>{expanded ? "Hide" : "View"}</small>
          </button>
        </td>
        <td>
          <button
            aria-controls={detailsId}
            aria-expanded={expanded}
            aria-label={`${expanded ? "Hide" : "View"} full HTML preview for ${row.url}`}
            className="sample-cell-button sample-preview-button"
            onClick={onToggle}
            title={row.html_preview}
            type="button"
          >
            <span>{row.html_preview || "No readable HTML text available."}</span>
            <small>{expanded ? "Hide" : "View"}</small>
          </button>
        </td>
        <td>
          <span className={`table-label ${row.label === 1 ? "table-label-phishing" : ""}`}>
            <i aria-hidden="true" />
            {label}
          </span>
        </td>
        <td>{row.source || "Unknown"}</td>
      </tr>
      {expanded && (
        <tr className="sample-expanded-row">
          <td colSpan={4}>
            <div className="sample-full-record" id={detailsId}>
              <section className="sample-full-field">
                <h5>Full URL</h5>
                <p className="sample-full-url">{row.url}</p>
              </section>
              <section className="sample-full-field">
                <h5>Full cleaned HTML text</h5>
                <pre>{row.html_content || row.html_preview || "No readable HTML text available."}</pre>
              </section>
            </div>
          </td>
        </tr>
      )}
    </>
  );
}

export default function ProjectDetails({ onClose }) {
  const closeButtonRef = useRef(null);
  const drawerRef = useRef(null);
  const [projectInfo, setProjectInfo] = useState(null);
  const [projectInfoLoading, setProjectInfoLoading] = useState(true);
  const [projectInfoError, setProjectInfoError] = useState("");
  const [projectInfoAttempt, setProjectInfoAttempt] = useState(0);
  const [showSamples, setShowSamples] = useState(false);
  const [sampleRecords, setSampleRecords] = useState([]);
  const [samplesLoading, setSamplesLoading] = useState(false);
  const [samplesError, setSamplesError] = useState("");
  const [expandedSampleUrl, setExpandedSampleUrl] = useState(null);

  useEffect(() => {
    const controller = new AbortController();
    async function loadProjectInfo() {
      setProjectInfoLoading(true);
      setProjectInfoError("");
      try {
        const response = await fetch(`${API_URL}/project-info`, {
          signal: controller.signal,
        });
        const payload = await response.json();
        if (!response.ok) {
          throw new Error(
            typeof payload.detail === "string"
              ? payload.detail
              : "Project information could not be loaded.",
          );
        }
        if (!payload.dataset?.splits || !payload.metrics || !payload.history) {
          throw new Error("The project information API returned incomplete data.");
        }
        setProjectInfo(payload);
      } catch (requestError) {
        if (requestError.name === "AbortError") return;
        setProjectInfoError(
          requestError instanceof Error
            ? requestError.message
            : "Unable to reach the project information service.",
        );
      } finally {
        if (!controller.signal.aborted) setProjectInfoLoading(false);
      }
    }
    loadProjectInfo();
    return () => controller.abort();
  }, [projectInfoAttempt]);

  const dataset = projectInfo?.dataset;
  const metrics = projectInfo?.metrics;
  const history = projectInfo?.history;
  const splits = dataset
    ? Object.entries(dataset.splits).map(([key, split]) => ({
      ...split,
      key,
      name: key === "val" ? "Validation" : key[0].toUpperCase() + key.slice(1),
    }))
    : [];
  const classCounts = dataset?.class_distribution;
  const htmlPercent = dataset
    ? (dataset.readable_html_rows / dataset.total_rows) * 100
    : 0;
  const metricCards = metrics
    ? [
      { label: "Accuracy", value: `${(metrics.accuracy * 100).toFixed(2)}%` },
      { label: "Precision", value: `${(metrics.precision * 100).toFixed(2)}%` },
      { label: "Recall", value: `${(metrics.recall * 100).toFixed(2)}%` },
      { label: "F1-score", value: `${(metrics.f1 * 100).toFixed(2)}%` },
      { label: "ROC AUC", value: `${(metrics.auc * 100).toFixed(2)}%` },
    ]
    : [];
  const epochs = history?.train_loss.length ?? 0;
  const bestValidationF1 = history?.val_f1.length
    ? Math.max(...history.val_f1)
    : 0;

  async function loadSamples() {
    setSamplesLoading(true);
    setSamplesError("");
    try {
      const response = await fetch(`${API_URL}/samples`);
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(
          typeof payload.detail === "string"
            ? payload.detail
            : "The sample records could not be loaded.",
        );
      }
      if (!Array.isArray(payload.samples)) {
        throw new Error("The samples API returned an invalid response.");
      }
      setSampleRecords(payload.samples);
    } catch (requestError) {
      setSamplesError(
        requestError instanceof Error
          ? requestError.message
          : "Unable to reach the samples service.",
      );
    } finally {
      setSamplesLoading(false);
    }
  }

  async function toggleSamples() {
    if (showSamples) {
      setShowSamples(false);
      setExpandedSampleUrl(null);
      return;
    }

    setShowSamples(true);
    if (sampleRecords.length === 0 && !samplesLoading) {
      await loadSamples();
    }
  }

  useEffect(() => {
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    closeButtonRef.current?.focus();

    function handleKeyDown(event) {
      if (event.key === "Escape") {
        onClose();
        return;
      }
      if (event.key !== "Tab" || !drawerRef.current) return;

      const focusableElements = drawerRef.current.querySelectorAll(
        'button:not([disabled]), a[href], input:not([disabled]), [tabindex]:not([tabindex="-1"])',
      );
      const firstElement = focusableElements[0];
      const lastElement = focusableElements[focusableElements.length - 1];
      if (event.shiftKey && document.activeElement === firstElement) {
        event.preventDefault();
        lastElement?.focus();
      } else if (!event.shiftKey && document.activeElement === lastElement) {
        event.preventDefault();
        firstElement?.focus();
      }
    }

    window.addEventListener("keydown", handleKeyDown);
    return () => {
      document.body.style.overflow = previousOverflow;
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [onClose]);

  return (
    <div
      className="details-backdrop"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <section
        aria-labelledby="project-details-title"
        aria-modal="true"
        className="details-drawer"
        ref={drawerRef}
        role="dialog"
      >
        <header className="details-header">
          <div>
            <p className="eyebrow">Project overview</p>
            <h2 id="project-details-title">Project Details</h2>
          </div>
          <button
            aria-label="Close project details"
            className="details-close"
            onClick={onClose}
            ref={closeButtonRef}
            type="button"
          >
            <svg aria-hidden="true" viewBox="0 0 20 20" fill="none">
              <path d="m5 5 10 10M15 5 5 15" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" />
            </svg>
          </button>
        </header>

        <div className="details-scroll">
          {projectInfoLoading ? (
            <div className="project-info-state" role="status">
              <span className="spinner samples-spinner" aria-hidden="true" />
              Loading current dataset and evaluation details…
            </div>
          ) : projectInfoError ? (
            <div className="project-info-error" role="alert">
              <p>{projectInfoError}</p>
              <button
                className="samples-retry"
                onClick={() => setProjectInfoAttempt((attempt) => attempt + 1)}
                type="button"
              >
                Retry
              </button>
            </div>
          ) : projectInfo && (
          <>
          <section className="details-section">
            <div className="details-section-heading">
              <div>
                <p className="eyebrow">Recovered multi-source dataset</p>
                <h3>Dataset information</h3>
              </div>
              <span className="details-total">
                {dataset.total_rows.toLocaleString()}
                <small>total samples</small>
              </span>
            </div>
            <div className="split-grid">
              {splits.map((split) => (
                <div key={split.key}>
                  <strong>{split.rows.toLocaleString()}</strong>
                  <span>{split.name}</span>
                </div>
              ))}
            </div>
            <div className="class-distribution">
              <div className="distribution-heading">
                <strong>Class distribution</strong>
                <span>Across all splits</span>
              </div>
              <div
                aria-label={`Legitimate ${classCounts.legitimate.toLocaleString()}; Phishing ${classCounts.phishing.toLocaleString()}`}
                className="distribution-track"
                role="img"
              >
                <span
                  className="distribution-legitimate"
                  style={{ width: `${(classCounts.legitimate / dataset.total_rows) * 100}%` }}
                />
                <span
                  className="distribution-phishing"
                  style={{ width: `${(classCounts.phishing / dataset.total_rows) * 100}%` }}
                />
              </div>
              <div className="distribution-legend">
                <span>
                  <i className="class-dot legitimate-dot" />Legitimate
                  <b>{classCounts.legitimate.toLocaleString()} · {((classCounts.legitimate / dataset.total_rows) * 100).toFixed(1)}%</b>
                </span>
                <span>
                  <i className="class-dot phishing-dot" />Phishing
                  <b>{classCounts.phishing.toLocaleString()} · {((classCounts.phishing / dataset.total_rows) * 100).toFixed(1)}%</b>
                </span>
              </div>
            </div>
            <div className="samples-heading">
              <h4 className="details-subheading">
                Dataset Samples <span>20 balanced held-out records across sources</span>
              </h4>
              <button
                aria-controls="dataset-samples-table"
                aria-expanded={showSamples}
                className="samples-toggle"
                onClick={toggleSamples}
                type="button"
              >
                {showSamples ? "Hide Sample Records" : "View 20 Sample Records"}
                <svg aria-hidden="true" className={showSamples ? "samples-chevron is-open" : "samples-chevron"} viewBox="0 0 16 16" fill="none">
                  <path d="m4 6 4 4 4-4" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
              </button>
            </div>
            {showSamples && (
              <div className="samples-expanded" id="dataset-samples-table">
                {samplesLoading ? (
                  <div className="samples-state" role="status">
                    <span className="spinner samples-spinner" aria-hidden="true" />
                    Loading sample records…
                  </div>
                ) : samplesError ? (
                  <div className="samples-error" role="alert">
                    <span>{samplesError}</span>
                    <button className="samples-retry" onClick={loadSamples} type="button">
                      Retry
                    </button>
                  </div>
                ) : (
                  <>
                    <div className="samples-table-toolbar">
                      <span>
                        {sampleRecords.length} real records
                        {sampleRecords.length > 0 && ` · ${sampleRecords.filter((row) => row.label === 0).length} legitimate · ${sampleRecords.filter((row) => row.label === 1).length} phishing`}
                      </span>
                      <span>Scroll to view all records</span>
                    </div>
                    <div className="details-table-wrap samples-table-wrap" tabIndex={0} role="region" aria-label="Held-out dataset sample records">
                      <table className="details-table samples-table">
                        <thead>
                          <tr><th>URL</th><th>HTML preview</th><th>Label</th><th>Source</th></tr>
                        </thead>
                        <tbody>
                          {sampleRecords.map((row) => (
                            <SampleTableRows
                              expanded={expandedSampleUrl === row.url}
                              key={row.url}
                              onToggle={() => setExpandedSampleUrl(
                                expandedSampleUrl === row.url ? null : row.url,
                              )}
                              row={row}
                            />
                          ))}
                        </tbody>
                      </table>
                    </div>
                    <p className="details-note">Previews show cleaned visible page text. Select a URL or preview to expand the full record.</p>
                  </>
                )}
              </div>
            )}
            <div className="dataset-meta-grid">
              <div>
                <h4 className="details-subheading">Column data types</h4>
                <dl className="dtype-list">
                  {Object.entries(dataset.columns).map(([column, dtype]) => (
                    <div key={column}><dt>{column}</dt><dd>{dtype}</dd></div>
                  ))}
                </dl>
              </div>
              <div>
                <h4 className="details-subheading">Dataset summary</h4>
                <dl className="dtype-list">
                  <div>
                    <dt>Combined shape</dt>
                    <dd>{dataset.total_rows.toLocaleString()} × {dataset.column_count}</dd>
                  </div>
                  <div>
                    <dt>URL length</dt>
                    <dd>mean {dataset.url_length.mean.toFixed(1)} · max {dataset.url_length.max.toLocaleString()}</dd>
                  </div>
                  <div>
                    <dt>Readable HTML rows</dt>
                    <dd>{dataset.readable_html_rows.toLocaleString()} · {htmlPercent.toFixed(2)}%</dd>
                  </div>
                  <div>
                    <dt>Cleaned text length</dt>
                    <dd>mean {dataset.cleaned_html_text_length.mean.toFixed(1)} · max {dataset.cleaned_html_text_length.max.toLocaleString()}</dd>
                  </div>
                  <div><dt>Label values</dt><dd>0 legitimate · 1 phishing</dd></div>
                </dl>
              </div>
            </div>
            <p className="details-note">
              HTML text statistics include only {dataset.cleaned_html_text_length.rows_with_text.toLocaleString()} rows with readable text after cleaning.
              Raw HTML is limited to 20,000 characters before preprocessing.
            </p>
          </section>

          <section className="details-section">
            <div className="details-section-heading">
              <div>
                <p className="eyebrow">Character + content analysis</p>
                <h3>Model information</h3>
              </div>
              <span className="epoch-badge">
                {epochs} {epochs === 1 ? "epoch" : "epochs"} · 12 default
              </span>
            </div>
            <div className="architecture-card">
              <div><span className="architecture-icon">URL</span><span><strong>URL branch</strong><small>Character-level CNN</small></span></div>
              <span className="architecture-join">+</span>
              <div><span className="architecture-icon html-icon">HTML</span><span><strong>HTML branch</strong><small>CNN + BiLSTM</small></span></div>
              <span className="architecture-arrow">→</span>
              <div><span className="architecture-icon fusion-icon">↔</span><span><strong>Fusion</strong><small>Concatenation</small></span></div>
            </div>
            <div className="best-score-row">
              <span>Best validation F1</span>
              <strong>{(bestValidationF1 * 100).toFixed(2)}%</strong>
              <small>Selected checkpoint</small>
            </div>
            <h4 className="details-subheading">
              Final test metrics <span>{metrics.test_samples.toLocaleString()} held-out samples</span>
            </h4>
            <div className="metric-grid">
              {metricCards.map((metric) => (
                <div className="metric-tile" key={metric.label}>
                  <span>{metric.label}</span><strong>{metric.value}</strong>
                </div>
              ))}
            </div>
          </section>

          <section className="details-section">
            <div className="details-section-heading">
              <div>
                <p className="eyebrow">Training & evaluation</p>
                <h3>Model visualizations</h3>
              </div>
            </div>
            <div className="details-chart-grid">
              <ClassDistributionChart splits={splits} />
              <SplitSizeChart splits={splits} total={dataset.total_rows} />
              <LineChart
                title="Training & validation loss"
                train={history.train_loss}
                validation={history.val_loss}
                min={0}
                max={Math.max(...history.train_loss, ...history.val_loss) * 1.1}
                epochs={epochs}
              />
              <LineChart
                title="Training & validation accuracy"
                train={history.train_accuracy}
                validation={history.val_accuracy}
                min={0.85}
                max={1}
                epochs={epochs}
                percent
              />
              <ConfusionMatrix
                matrix={metrics.confusion_matrix}
                testSamples={metrics.test_samples}
              />
              <DatasetCoverageCard dataset={dataset} />
            </div>
          </section>

          <section className="details-section details-about">
            <p className="eyebrow">About this project</p>
            <p>
              A defensive phishing-detection system that combines URL character
              patterns with readable webpage content. Training automatically
              uses CUDA when available and otherwise falls back to CPU.
            </p>
            <span className="runtime-note">Device selection: automatic · CUDA / CPU</span>
          </section>
          </>
          )}
        </div>
      </section>
    </div>
  );
}

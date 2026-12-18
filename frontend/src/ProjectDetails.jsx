import { useEffect, useRef, useState } from "react";

const API_URL = (import.meta.env.VITE_API_URL || "http://127.0.0.1:8000")
  .replace(/\/+$/, "");

const trainingHistory = {
  trainLoss: [
    0.2975, 0.1301, 0.0901, 0.0643, 0.0542, 0.0417,
    0.0306, 0.0336, 0.0287, 0.0155, 0.0183, 0.0133,
  ],
  validationLoss: [
    0.1497, 0.1144, 0.0966, 0.1000, 0.0935, 0.0996,
    0.1327, 0.1159, 0.0899, 0.1451, 0.1081, 0.1092,
  ],
  trainAccuracy: [
    0.8730, 0.9538, 0.9695, 0.9791, 0.9816, 0.9868,
    0.9890, 0.9881, 0.9904, 0.9953, 0.9932, 0.9958,
  ],
  validationAccuracy: [
    0.9410, 0.9650, 0.9678, 0.9610, 0.9700, 0.9646,
    0.9637, 0.9664, 0.9705, 0.9632, 0.9714, 0.9723,
  ],
};

const rocPoints = [
  [0, 0], [0.0008, 0.3842], [0.0008, 0.476], [0.0008, 0.5269],
  [0.0008, 0.5569], [0.0008, 0.5828], [0.0008, 0.5988], [0.0008, 0.6198],
  [0.0008, 0.6387], [0.0017, 0.6597], [0.0017, 0.7615], [0.0033, 0.7844],
  [0.0067, 0.8593], [0.01, 0.9271], [0.0133, 0.9421], [0.0208, 0.9551],
  [0.0258, 0.9611], [0.0341, 0.9671], [0.0416, 0.9721], [0.0508, 0.976],
  [0.0699, 0.981], [0.0974, 0.986], [0.1424, 0.989], [0.1965, 0.993],
  [0.2365, 0.997], [1, 1],
];

const metricCards = [
  { label: "Accuracy", value: "96.69%" },
  { label: "Precision", value: "96.13%" },
  { label: "Recall", value: "96.61%" },
  { label: "F1-score", value: "96.37%" },
  { label: "ROC AUC", value: "99.36%" },
];

function chartPath(values, min, max) {
  const left = 35;
  const top = 12;
  const width = 270;
  const height = 94;
  return values
    .map((value, index) => {
      const x = left + (index / (values.length - 1)) * width;
      const y = top + height - ((value - min) / (max - min)) * height;
      return `${index === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
}

function LineChart({ title, train, validation, min, max, percent = false }) {
  const trainPath = chartPath(train, min, max);
  const validationPath = chartPath(validation, min, max);
  const yLabel = (value) => (percent ? `${Math.round(value * 100)}%` : value.toFixed(2));

  return (
    <div className="details-chart-card">
      <h4>{title}</h4>
      <svg
        aria-label={`${title}: training and validation over 12 epochs`}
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
        <text x="305" y="124" textAnchor="end" className="chart-axis-label">12 epochs</text>
      </svg>
      <div className="chart-legend">
        <span><i className="legend-train" />Training</span>
        <span><i className="legend-validation" />Validation</span>
      </div>
    </div>
  );
}

function ConfusionMatrix() {
  const cells = [
    { value: "1,162", caption: "True legitimate", tone: "matrix-correct" },
    { value: "39", caption: "False phishing alert", tone: "matrix-error" },
    { value: "34", caption: "Missed phishing", tone: "matrix-error" },
    { value: "968", caption: "True phishing", tone: "matrix-correct-strong" },
  ];

  return (
    <div className="details-chart-card">
      <h4>Confusion matrix <span>Test set · 2,203 samples</span></h4>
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

function RocChart() {
  const points = rocPoints
    .map(([fpr, tpr], index) => {
      const x = 36 + fpr * 270;
      const y = 111 - tpr * 92;
      return `${index === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  return (
    <div className="details-chart-card">
      <h4>ROC curve <span>AUC 0.9936</span></h4>
      <svg
        aria-label="Test-set ROC curve, area under the curve 0.9936"
        className="details-roc-chart"
        role="img"
        viewBox="0 0 330 145"
      >
        <line x1="36" x2="306" y1="111" y2="19" className="chart-grid-line chart-diagonal" />
        <line x1="36" x2="306" y1="111" y2="111" className="chart-axis-line" />
        <line x1="36" x2="36" y1="19" y2="111" className="chart-axis-line" />
        <path d={points} className="chart-roc-line" />
        <text x="171" y="136" textAnchor="middle" className="chart-axis-label">False positive rate</text>
        <text x="14" y="65" textAnchor="middle" className="chart-axis-label" transform="rotate(-90 14 65)">True positive rate</text>
      </svg>
      <p className="details-chart-note">Curve sampled from the held-out test predictions.</p>
    </div>
  );
}

function ClassDistributionChart() {
  const splits = [
    { name: "Train", legitimate: 5602, phishing: 4677 },
    { name: "Validation", legitimate: 1200, phishing: 1003 },
    { name: "Test", legitimate: 1201, phishing: 1002 },
  ];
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
          const total = split.legitimate + split.phishing;
          const legitimateWidth = (split.legitimate / total) * barWidth;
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
                {split.legitimate.toLocaleString()} / {split.phishing.toLocaleString()}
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

function SplitSizeChart() {
  const splits = [
    { name: "Train", value: 10279 },
    { name: "Validation", value: 2203 },
    { name: "Test", value: 2203 },
  ];
  const baseline = 112;
  const chartHeight = 75;
  const maxValue = 11000;
  const positions = [86, 169, 252];

  return (
    <div className="details-chart-card">
      <h4>Dataset split sizes <span>14,685 total</span></h4>
      <svg
        aria-label="Train 10,279; validation 2,203; test 2,203 samples"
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
          const height = (split.value / maxValue) * chartHeight;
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
                {split.value.toLocaleString()}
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
  const [showSamples, setShowSamples] = useState(false);
  const [sampleRecords, setSampleRecords] = useState([]);
  const [samplesLoading, setSamplesLoading] = useState(false);
  const [samplesError, setSamplesError] = useState("");
  const [expandedSampleUrl, setExpandedSampleUrl] = useState(null);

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
          <section className="details-section">
            <div className="details-section-heading">
              <div>
                <p className="eyebrow">CompPhish dataset</p>
                <h3>Dataset information</h3>
              </div>
              <span className="details-total">14,685 <small>total samples</small></span>
            </div>
            <div className="split-grid">
              <div><strong>10,279</strong><span>Training</span></div>
              <div><strong>2,203</strong><span>Validation</span></div>
              <div><strong>2,203</strong><span>Test</span></div>
            </div>
            <div className="class-distribution">
              <div className="distribution-heading">
                <strong>Class distribution</strong>
                <span>Across all splits</span>
              </div>
              <div aria-label="Legitimate 8,003; Phishing 6,682" className="distribution-track" role="img">
                <span className="distribution-legitimate" />
                <span className="distribution-phishing" />
              </div>
              <div className="distribution-legend">
                <span><i className="class-dot legitimate-dot" />Legitimate <b>8,003 · 54.5%</b></span>
                <span><i className="class-dot phishing-dot" />Phishing <b>6,682 · 45.5%</b></span>
              </div>
            </div>
            <div className="samples-heading">
              <h4 className="details-subheading">Dataset Samples <span>20 real CompPhish records</span></h4>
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
                    <div className="details-table-wrap samples-table-wrap" tabIndex={0} role="region" aria-label="CompPhish sample records">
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
                  <div><dt>url</dt><dd>object · text</dd></div>
                  <div><dt>html</dt><dd>object · text</dd></div>
                  <div><dt>label</dt><dd>int64 · binary</dd></div>
                  <div><dt>source</dt><dd>object · category</dd></div>
                </dl>
              </div>
              <div>
                <h4 className="details-subheading">Dataset summary</h4>
                <dl className="dtype-list">
                  <div><dt>Combined shape</dt><dd>14,685 × 4</dd></div>
                  <div><dt>URL length</dt><dd>mean 39.95 · max 6,310</dd></div>
                  <div><dt>HTML length</dt><dd>mean 64,921 · max 100,000</dd></div>
                  <div><dt>Label values</dt><dd>0 legitimate · 1 phishing</dd></div>
                </dl>
              </div>
            </div>
            <p className="details-note">Length statistics are raw character counts across train, validation, and test files. HTML is truncated to 20,000 characters for model input.</p>
          </section>

          <section className="details-section">
            <div className="details-section-heading">
              <div>
                <p className="eyebrow">Character + content analysis</p>
                <h3>Model information</h3>
              </div>
              <span className="epoch-badge">12 epochs</span>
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
              <strong>96.95%</strong>
              <small>Selected checkpoint</small>
            </div>
            <h4 className="details-subheading">Final test metrics <span>2,203 held-out samples</span></h4>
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
              <ClassDistributionChart />
              <SplitSizeChart />
              <LineChart title="Training & validation loss" train={trainingHistory.trainLoss} validation={trainingHistory.validationLoss} min={0} max={0.32} />
              <LineChart title="Training & validation accuracy" train={trainingHistory.trainAccuracy} validation={trainingHistory.validationAccuracy} min={0.85} max={1} percent />
              <ConfusionMatrix />
              <RocChart />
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
        </div>
      </section>
    </div>
  );
}

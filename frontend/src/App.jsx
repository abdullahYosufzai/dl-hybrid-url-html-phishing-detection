import { useCallback, useEffect, useRef, useState } from "react";
import ProjectDetails from "./ProjectDetails.jsx";

const API_URL = (import.meta.env.VITE_API_URL || "http://127.0.0.1:8000")
  .replace(/\/+$/, "");

function ShieldIcon() {
  return (
    <svg
      aria-hidden="true"
      className="shield-icon"
      viewBox="0 0 24 24"
      fill="none"
    >
      <path
        d="M12 3 19 6v5.5c0 4.6-3 7.7-7 9.5-4-1.8-7-4.9-7-9.5V6l7-3Z"
        stroke="currentColor"
        strokeWidth="1.7"
        strokeLinejoin="round"
      />
      <path
        d="m9 12 2 2 4-4"
        stroke="currentColor"
        strokeWidth="1.7"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function ResultCard({ result }) {
  const isPhishing = result.prediction === "Phishing";

  return (
    <section
      aria-live="polite"
      className={`result-card ${isPhishing ? "result-danger" : "result-safe"}`}
    >
      <div className="result-heading">
        <span className="result-symbol" aria-hidden="true">
          {isPhishing ? "!" : "✓"}
        </span>
        <div>
          <p className="eyebrow">Analysis complete</p>
          <h2>
            {isPhishing
              ? "⚠️ Phishing Detected"
              : "✅ Safe / Legitimate"}
          </h2>
        </div>
      </div>
      <div className="probability-row">
        <div>
          <span className="result-label">Phishing probability</span>
          <strong>{result.phishing_probability_percentage.toFixed(1)}%</strong>
        </div>
        <span className="confidence-pill">{result.confidence_message}</span>
      </div>
      <div
        aria-label={`Phishing probability ${result.phishing_probability_percentage}%`}
        className="probability-track"
        role="img"
      >
        <span
          className="probability-fill"
          style={{ width: `${result.phishing_probability_percentage}%` }}
        />
      </div>
      <p className="result-explanation">{result.explanation}</p>
    </section>
  );
}

export default function App() {
  const [detailsOpen, setDetailsOpen] = useState(false);
  const [url, setUrl] = useState("");
  const [html, setHtml] = useState("");
  const [testSamples, setTestSamples] = useState([]);
  const [testSamplesError, setTestSamplesError] = useState("");
  const [selectedTestSampleId, setSelectedTestSampleId] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const detailsButtonRef = useRef(null);
  const selectedTestSample = testSamples.find(
    (sample) => sample.id === selectedTestSampleId,
  );

  useEffect(() => {
    const controller = new AbortController();
    async function loadTestSamples() {
      try {
        const response = await fetch(
          `${import.meta.env.BASE_URL}presentation_test_samples.json`,
          { signal: controller.signal },
        );
        if (!response.ok) {
          throw new Error("Presentation test samples could not be loaded.");
        }
        const payload = await response.json();
        if (!Array.isArray(payload.samples) || payload.samples.length !== 50) {
          throw new Error("The presentation test sample file is invalid.");
        }
        setTestSamples(payload.samples);
      } catch (requestError) {
        if (requestError.name === "AbortError") return;
        setTestSamplesError(
          requestError instanceof Error
            ? requestError.message
            : "Unable to load presentation test samples.",
        );
      }
    }
    loadTestSamples();
    return () => controller.abort();
  }, []);

  const closeDetails = useCallback(() => {
    setDetailsOpen(false);
    requestAnimationFrame(() => detailsButtonRef.current?.focus());
  }, []);

  async function handleSubmit(event) {
    event.preventDefault();
    if (!url.trim()) {
      setError("Enter a URL before starting the analysis.");
      setResult(null);
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          url: url.trim(),
          html: html.trim() || null,
        }),
      });
      const payload = await response.json();
      if (!response.ok) {
        const detail =
          typeof payload.detail === "string"
            ? payload.detail
            : "The analysis request could not be completed.";
        throw new Error(detail);
      }
      setResult(payload);
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Unable to reach the prediction service.",
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="page-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="Hybrid Phishing Detector home">
          <span className="brand-mark">
            <ShieldIcon />
          </span>
          <span>Signal<span className="brand-dot">.</span></span>
        </a>
        <div className="topbar-actions">
          <span className="model-status">
            <span className="status-dot" />
            Hybrid model
          </span>
          <button
            aria-haspopup="dialog"
            className="details-trigger"
            onClick={() => setDetailsOpen(true)}
            ref={detailsButtonRef}
            type="button"
          >
            <svg aria-hidden="true" viewBox="0 0 20 20" fill="none">
              <circle cx="10" cy="10" r="7.25" stroke="currentColor" strokeWidth="1.5" />
              <path d="M10 9v4M10 6.5h.01" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" />
            </svg>
            <span>Project Details</span>
          </button>
        </div>
      </header>

      <section className="hero">
        <div className="hero-kicker">
          <span className="kicker-line" />
          URL + page content analysis
        </div>
        <h1>
          Hybrid Phishing
          <span> Detector</span>
        </h1>
        <p className="hero-copy">
          Check a link with a trained model that analyzes both its URL and the
          visible text of its page.
        </p>
      </section>

      <div className="content-grid">
        <section className="form-card" aria-labelledby="scan-title">
          <div className="form-card-heading">
            <div>
              <p className="eyebrow">Website scanner</p>
              <h2 id="scan-title">Analyze a website</h2>
            </div>
            <span className="input-count">01 / 02</span>
          </div>
          <form onSubmit={handleSubmit}>
            <div className="presentation-sample-picker">
              <div className="presentation-sample-heading">
                <label htmlFor="presentation-sample">
                  Presentation test case <span>(optional)</span>
                </label>
                <a
                  download
                  href={`${import.meta.env.BASE_URL}presentation_test_samples.json`}
                >
                  Download JSON
                </a>
              </div>
              <select
                id="presentation-sample"
                onChange={(event) => {
                  const sample = testSamples.find(
                    (item) => item.id === event.target.value,
                  );
                  setSelectedTestSampleId(sample?.id || "");
                  if (sample) {
                    setUrl(sample.url);
                    setHtml(sample.html);
                    setError("");
                    setResult(null);
                  }
                }}
                value={selectedTestSampleId}
              >
                <option value="">
                  {testSamplesError
                    ? "Samples unavailable"
                    : `Choose from ${testSamples.length || 50} balanced cases`}
                </option>
                {testSamples.map((sample) => (
                  <option key={sample.id} value={sample.id}>
                    {sample.id} · {sample.label_name} · {sample.source} ·{" "}
                    {sample.html_available ? "with HTML" : "URL only"}
                  </option>
                ))}
              </select>
              {selectedTestSample ? (
                <p className="field-hint">
                  Ground-truth label: <strong>{selectedTestSample.label_name}</strong>.
                  {selectedTestSample.html_available
                    ? " Sanitized visible-text HTML was loaded."
                    : " This case tests URL-only input."}
                </p>
              ) : (
                <p className="field-hint">
                  Choose a held-out test example to fill the URL and HTML fields.
                  Labels are ground truth; the model may disagree.
                  {testSamplesError ? ` ${testSamplesError}` : ""}
                </p>
              )}
            </div>
            <label htmlFor="url">Website URL</label>
            <div className="url-field">
              <span className="url-prefix" aria-hidden="true">↗</span>
              <input
                autoComplete="url"
                id="url"
                maxLength={2048}
                onChange={(event) => {
                  setUrl(event.target.value);
                  setSelectedTestSampleId("");
                }}
                placeholder="https://example.com"
                type="text"
                value={url}
                required
              />
            </div>
            <div className="field-label-row">
              <label htmlFor="html">HTML content <span>(optional)</span></label>
              <span className="input-count">02 / 02</span>
            </div>
            <textarea
              id="html"
              maxLength={1_000_000}
              onChange={(event) => {
                setHtml(event.target.value);
                setSelectedTestSampleId("");
              }}
              placeholder={"Paste page HTML here for a more complete analysis…\n\n<html>\n  ...\n</html>"}
              rows={8}
              value={html}
            />
            <p className="field-hint">
              HTML is sent to the configured prediction API; the site is never
              fetched from the URL.
            </p>
            {error && (
              <p className="error-message" role="alert">
                <span aria-hidden="true">!</span>
                {error}
              </p>
            )}
            <button className="analyze-button" disabled={loading} type="submit">
              {loading ? (
                <>
                  <span className="spinner" aria-hidden="true" />
                  Analyzing website…
                </>
              ) : (
                <>
                  Analyze website
                  <span aria-hidden="true">→</span>
                </>
              )}
            </button>
          </form>
          <div className="privacy-note">
            <span aria-hidden="true">◇</span>
            Analysis uses the submitted URL and optional HTML only.
          </div>
        </section>

        <aside className="side-panel">
          <div className="side-icon"><ShieldIcon /></div>
          <p className="eyebrow">Two signals. One check.</p>
          <h2>Look beyond the link.</h2>
          <p>
            The hybrid model combines URL patterns with readable page content
            to assess the likelihood of phishing.
          </p>
          <div className="signal-list">
            <div className="signal-item">
              <span className="signal-number">01</span>
              <span><strong>URL patterns</strong><small>Domain and character-level signals</small></span>
            </div>
            <div className="signal-item">
              <span className="signal-number">02</span>
              <span><strong>Page content</strong><small>Visible text from optional HTML</small></span>
            </div>
          </div>
          <div className="side-disclaimer">
            Model predictions are estimates and are not a guarantee of safety.
          </div>
        </aside>
      </div>

      {result && <ResultCard result={result} />}
      {result && selectedTestSample && (
        <p className="demo-label-comparison" role="status">
          Dataset label: <strong>{selectedTestSample.label_name}</strong>
          {" · "}Model prediction: <strong>{result.prediction}</strong>
          {" · "}
          {selectedTestSample.label_name === result.prediction
            ? "Match"
            : "Different from ground truth"}
        </p>
      )}

      {detailsOpen && <ProjectDetails onClose={closeDetails} />}

      <footer className="page-footer">
        <span>Hybrid Phishing Detector</span>
        <span>Use caution with unfamiliar links</span>
      </footer>
    </main>
  );
}

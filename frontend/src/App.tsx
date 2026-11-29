import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiClientError,
  FIVE_CATEGORIES,
  OPEN_WORLD_WARNING_TEXT,
  PredictionResponse,
  SUPPORTED_EXTENSIONS,
  checkBackendHealth,
  formatCategoryLabel,
  getApiBaseUrl,
  predictWasteImage,
  validateSelectedImageFile,
} from "./api";

type BackendHealthState =
  | { state: "checking"; detail: string }
  | { state: "online"; detail: string; modelIdentifier: string }
  | { state: "offline"; detail: string };

function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function App() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [isDragActive, setIsDragActive] = useState<boolean>(false);
  const [isPredicting, setIsPredicting] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [health, setHealth] = useState<BackendHealthState>({
    state: "checking",
    detail: "Checking backend...",
  });

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const apiBaseUrl = getApiBaseUrl();

  const refreshHealth = useCallback(async () => {
    setHealth({ state: "checking", detail: "Checking backend..." });
    try {
      const status = await checkBackendHealth();
      if (status.model_loaded) {
        const deviceLabel = (status.device || "cpu").toUpperCase();
        setHealth({
          state: "online",
          detail: `Backend Online (${deviceLabel})`,
          modelIdentifier: status.model_identifier,
        });
      } else {
        setHealth({
          state: "offline",
          detail: status.error || "Backend reachable, but five-class model is not loaded.",
        });
      }
    } catch (err) {
      const msg =
        err instanceof Error
          ? err.message
          : `Backend unavailable at ${apiBaseUrl}.`;
      setHealth({
        state: "offline",
        detail: msg,
      });
    }
  }, [apiBaseUrl]);

  useEffect(() => {
    void refreshHealth();
  }, [refreshHealth]);

  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl(null);
      return;
    }

    const objectUrl = URL.createObjectURL(selectedFile);
    setPreviewUrl(objectUrl);
    return () => {
      if (typeof URL.revokeObjectURL === "function") {
        URL.revokeObjectURL(objectUrl);
      }
    };
  }, [selectedFile]);

  const handleFileCandidate = useCallback((file: File | null | undefined) => {
    setPrediction(null);
    if (!file) {
      setSelectedFile(null);
      setErrorMessage("Please select an image file to upload.");
      return;
    }

    const validationError = validateSelectedImageFile(file);
    if (validationError) {
      setSelectedFile(null);
      setErrorMessage(validationError);
      return;
    }

    setErrorMessage(null);
    setSelectedFile(file);
  }, []);

  const handleFileInputChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0] ?? null;
    if (file) {
      handleFileCandidate(file);
    }
  };

  const handleDragOver = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    if (!isDragActive) {
      setIsDragActive(true);
    }
  };

  const handleDragLeave = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragActive(false);
  };

  const handleDrop = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragActive(false);
    const droppedFile = event.dataTransfer.files?.[0] ?? null;
    handleFileCandidate(droppedFile);
  };

  const handleClear = () => {
    setSelectedFile(null);
    setPrediction(null);
    setErrorMessage(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  const handlePredict = async () => {
    if (!selectedFile) {
      setErrorMessage("No image selected. Upload a JPG, PNG, WEBP, BMP, or TIFF image first.");
      return;
    }

    const validationError = validateSelectedImageFile(selectedFile);
    if (validationError) {
      setErrorMessage(validationError);
      return;
    }

    setIsPredicting(true);
    setErrorMessage(null);
    setPrediction(null);

    try {
      const response = await predictWasteImage(selectedFile);
      setPrediction(response);
    } catch (err) {
      if (err instanceof ApiClientError && err.errorCode === "BACKEND_UNAVAILABLE") {
        setHealth({ state: "offline", detail: err.message });
      }
      const message =
        err instanceof Error
          ? err.message
          : "Unexpected error during waste image classification.";
      setErrorMessage(message);
    } finally {
      setIsPredicting(false);
    }
  };

  const orderedProbabilities: Array<[string, number]> = prediction
    ? Object.entries(prediction.class_probabilities).sort((a, b) => b[1] - a[1])
    : [];

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand-group">
            <div className="brand-mark" aria-hidden="true">
              SW
            </div>
            <div>
              <h1 className="brand-title">SmartWaste AI</h1>
              <p className="brand-subtitle">Five-Class Closed-Set Waste Classifier</p>
            </div>
          </div>

          <nav className="nav-links" aria-label="Primary Navigation">
            <a href="#classifier-workspace">Classifier</a>
            <a href="#supported-materials">Supported Categories</a>
            <a href="#limitations">Limitations</a>
            <button
              type="button"
              className={`status-pill status-${health.state}`}
              onClick={() => void refreshHealth()}
              title={`API Base URL: ${apiBaseUrl} — Click to re-check`}
            >
              <span className="status-dot" aria-hidden="true" />
              <span>{health.state === "offline" ? "Backend Unavailable" : health.detail}</span>
            </button>
          </nav>
        </div>
      </header>

      <main className="main-container">
        <section className="notice-banner" id="limitations" aria-label="Model Scope Warning">
          <strong className="notice-title">Closed-Set Recognition Notice:</strong>
          <p className="notice-body">{OPEN_WORLD_WARNING_TEXT}</p>
        </section>

        {health.state === "offline" && (
          <section className="error-alert backend-offline-alert" role="status">
            <strong>Backend Connection Issue:</strong> {health.detail}
          </section>
        )}

        <section className="workspace-grid" id="classifier-workspace">
          <article className="panel upload-panel">
            <div className="panel-header">
              <h2>1. Upload Waste Image</h2>
              <span className="panel-meta">Max 10 MB • JPG, PNG, WEBP, BMP, TIFF</span>
            </div>

            <div
              className={`dropzone ${isDragActive ? "dropzone-active" : ""}`}
              data-testid="upload-dropzone"
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
              role="region"
              aria-label="Image dropzone"
            >
              <input
                ref={fileInputRef}
                id="waste-image-input"
                data-testid="file-input"
                type="file"
                accept={SUPPORTED_EXTENSIONS.join(",")}
                onChange={handleFileInputChange}
                className="visually-hidden-input"
              />

              {previewUrl && selectedFile ? (
                <div className="preview-wrapper">
                  <img
                    src={previewUrl}
                    alt={`Preview of ${selectedFile.name}`}
                    className="preview-image"
                  />
                  <div className="file-chip">
                    <span className="file-name">{selectedFile.name}</span>
                    <span className="file-size">{formatFileSize(selectedFile.size)}</span>
                  </div>
                </div>
              ) : (
                <div className="dropzone-placeholder">
                  <div className="upload-icon" aria-hidden="true">
                    +
                  </div>
                  <p className="dropzone-headline">Drag and drop a waste image here</p>
                  <p className="dropzone-sub">
                    or choose an image file from your device for 5-class inference
                  </p>
                </div>
              )}

              <div className="upload-actions-inline">
                <label htmlFor="waste-image-input" className="btn btn-secondary">
                  {selectedFile ? "Change Image" : "Choose Image"}
                </label>
                {selectedFile && (
                  <button
                    type="button"
                    className="btn btn-ghost"
                    onClick={handleClear}
                    disabled={isPredicting}
                  >
                    Clear
                  </button>
                )}
              </div>
            </div>

            <div className="predict-action-row">
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => void handlePredict()}
                disabled={isPredicting || !selectedFile}
              >
                {isPredicting ? "Analyzing Image..." : "Predict Material"}
              </button>
            </div>

            {isPredicting && (
              <div className="loading-state" role="status" aria-live="polite">
                <span className="spinner" aria-hidden="true" />
                <span>Running five-class SigLIP inference on backend...</span>
              </div>
            )}

            {errorMessage && (
              <div className="error-alert" role="alert">
                <strong>Error:</strong> {errorMessage}
              </div>
            )}
          </article>

          <article className="panel results-panel">
            <div className="panel-header">
              <h2>2. Prediction Results</h2>
              {prediction && (
                <span className="latency-badge">
                  Latency: {prediction.inference_time_ms.toFixed(1)} ms
                </span>
              )}
            </div>

            {prediction ? (
              <div className="results-content" data-testid="prediction-results">
                <div className="top-prediction-card">
                  <div className="top-prediction-meta">
                    <span className="metric-label">Predicted Category</span>
                    <div className="top-category-value">
                      {formatCategoryLabel(prediction.predicted_category)}
                    </div>
                  </div>
                  <div className="top-confidence-block">
                    <span className="metric-label">Confidence</span>
                    <div className="top-confidence-value">
                      {(prediction.confidence * 100).toFixed(1)}%
                    </div>
                  </div>
                </div>

                {prediction.is_low_confidence && prediction.warning && (
                  <div className="low-conf-warning" role="status">
                    <strong>Low Confidence Notice:</strong> {prediction.warning}
                  </div>
                )}

                <div className="prob-section">
                  <h3>Five-Class Softmax Distribution</h3>
                  <ul className="prob-list" aria-label="Class probabilities">
                    {orderedProbabilities.map(([category, prob]) => {
                      const pct = Math.max(0, Math.min(100, prob * 100));
                      const isWinner =
                        category.toLowerCase() === prediction.predicted_category.toLowerCase();
                      return (
                        <li
                          key={category}
                          className={`prob-row ${isWinner ? "prob-row-top" : ""}`}
                        >
                          <div className="prob-row-header">
                            <span className="prob-label">{formatCategoryLabel(category)}</span>
                            <span className="prob-pct">{pct.toFixed(2)}%</span>
                          </div>
                          <div className="prob-bar-track" aria-hidden="true">
                            <div
                              className="prob-bar-fill"
                              style={{ width: `${pct.toFixed(2)}%` }}
                            />
                          </div>
                        </li>
                      );
                    })}
                  </ul>
                </div>

                <div className="model-meta-footnote">
                  <span>Model: {prediction.model_identifier}</span>
                </div>
              </div>
            ) : (
              <div className="empty-results">
                <p className="empty-title">No classification result yet</p>
                <p className="empty-sub">
                  Upload a waste photo and click <strong>Predict Material</strong> to view
                  live probabilities from the FastAPI backend.
                </p>
              </div>
            )}
          </article>
        </section>

        <section className="categories-footer" id="supported-materials">
          <h2>Supported Five-Class Materials</h2>
          <div className="category-pills">
            {FIVE_CATEGORIES.map((cat) => (
              <span key={cat} className="category-pill">
                {formatCategoryLabel(cat)}
              </span>
            ))}
          </div>
          <p className="footer-note">
            Configured API Endpoint: <code>{apiBaseUrl}/predict</code> • Closed-set research
            model (no OOD or dedicated textile detector integrated).
          </p>
        </section>
      </main>
    </div>
  );
}

export default App;

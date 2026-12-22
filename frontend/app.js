const BACKEND_BASE_URL =
  window.RESEARCH_BACKEND_URL || "";

const RESEARCH_ENDPOINT = `${BACKEND_BASE_URL.replace(/\/+$/, "")}/research`;
const REQUEST_TIMEOUT_MS = 120_000;

const form = document.getElementById("research-form");
const queryInput = document.getElementById("query-input");
const submitBtn = document.getElementById("submit-btn");
const statusBox = document.getElementById("status-box");
const resultsSection = document.getElementById("results");

const metricApproved = document.getElementById("metric-approved");
const metricObjectives = document.getElementById("metric-objectives");
const metricRetries = document.getElementById("metric-retries");

const objectivesPanel = document.getElementById("objectives-panel");
const objectivesList = document.getElementById("objectives-list");
const improvementsPanel = document.getElementById("improvements-panel");
const improvementsList = document.getElementById("improvements-list");
const reportContent = document.getElementById("report-content");

function setStatus(type, message) {
  statusBox.className = `status ${type}`;
  statusBox.textContent = message;
  statusBox.classList.remove("hidden");
}

function renderMarkdown(markdownText) {
  if (window.marked && typeof window.marked.parse === "function") {
    return window.marked.parse(markdownText);
  }
  return markdownText
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/\n/g, "<br>");
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const query = queryInput.value.trim();

  if (!query) {
    setStatus("warn", "Please enter a research topic to begin.");
    return;
  }

  submitBtn.disabled = true;
  resultsSection.classList.add("hidden");
  setStatus("info", "Agents are researching... This may take up to a minute.");

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

  try {
    const response = await fetch(RESEARCH_ENDPOINT, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query }),
      signal: controller.signal,
    });

    const rawText = await response.text();
    let payload = null;
    try {
      payload = rawText ? JSON.parse(rawText) : null;
    } catch {
      payload = null;
    }

    if (!response.ok) {
      const detail =
        payload && payload.detail ? payload.detail : rawText || `HTTP ${response.status}`;
      setStatus("error", `🚨 Research pipeline failed: ${detail}`);
      return;
    }

    const data = payload || {};
    const report = data.report || "No report was returned.";
    const objectives = Array.isArray(data.objectives) ? data.objectives : [];
    const isApproved = Boolean(data.is_approved);
    const improvements = Array.isArray(data.improvements) ? data.improvements : [];
    const retriesUsed = Number.isFinite(data.retries_used) ? data.retries_used : 0;

    metricApproved.textContent = isApproved ? "Yes" : "No";
    metricObjectives.textContent = String(objectives.length);
    metricRetries.textContent = String(retriesUsed);

    objectivesList.innerHTML = "";
    if (objectives.length > 0) {
      for (const obj of objectives) {
        const li = document.createElement("li");
        li.textContent = obj;
        objectivesList.appendChild(li);
      }
      objectivesPanel.classList.remove("hidden");
    } else {
      objectivesPanel.classList.add("hidden");
    }

    improvementsList.innerHTML = "";
    if (improvements.length > 0 && !isApproved) {
      for (const imp of improvements) {
        const li = document.createElement("li");
        li.textContent = imp;
        improvementsList.appendChild(li);
      }
      improvementsPanel.classList.remove("hidden");
    } else {
      improvementsPanel.classList.add("hidden");
    }

    reportContent.innerHTML = renderMarkdown(report);
    resultsSection.classList.remove("hidden");
    setStatus("success", "Research Complete!");
  } catch (err) {
    if (err && err.name === "AbortError") {
      setStatus(
        "error",
        "🚨 Request timed out. The research pipeline may be taking longer than expected."
      );
    } else if (err instanceof TypeError) {
      setStatus(
        "error",
        `🚨 Connection Error: Could not reach ${RESEARCH_ENDPOINT} (check server status and CORS).`
      );
    } else {
      setStatus("error", `🚨 An unexpected error occurred: ${err.message || err}`);
    }
  } finally {
    clearTimeout(timeoutId);
    submitBtn.disabled = false;
  }
});
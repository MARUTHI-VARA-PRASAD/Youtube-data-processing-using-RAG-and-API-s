const ingestForm = document.getElementById("ingestForm");
const videoUrlInput = document.getElementById("videoUrl");
const forceIngestInput = document.getElementById("forceIngest");
const ingestResult = document.getElementById("ingestResult");
const ingestBtn = document.getElementById("ingestBtn");
let loadingTimer = null;
let loadingStartedAt = 0;

function showResult(text) {
  ingestResult.textContent = text;
}

function startLoading() {
  ingestResult.classList.add("loading");
  loadingStartedAt = Date.now();
  let dotCount = 0;

  loadingTimer = setInterval(() => {
    dotCount = (dotCount + 1) % 4;
    const dots = ".".repeat(dotCount);
    const elapsedSec = Math.floor((Date.now() - loadingStartedAt) / 1000);
    showResult(
      `Ingesting video${dots}\nThis can take time if fallback transcription is needed.\nElapsed: ${elapsedSec}s`
    );
  }, 500);
}

function stopLoading() {
  if (loadingTimer) {
    clearInterval(loadingTimer);
    loadingTimer = null;
  }
  ingestResult.classList.remove("loading");
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

ingestForm.addEventListener("submit", async (event) => {
  event.preventDefault();

  const url = videoUrlInput.value.trim();
  if (!url) {
    showResult("Please enter a valid YouTube URL.");
    return;
  }

  ingestBtn.disabled = true;
  startLoading();

  try {
    const startRes = await fetch("/ingest-video", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        url,
        force: forceIngestInput.checked
      })
    });
    const startData = await startRes.json();
    if (!startRes.ok) {
      throw new Error(startData.message || startData.error || "Failed to start ingestion");
    }

    const jobId = startData.job_id;
    if (!jobId) {
      throw new Error("Missing job id from server.");
    }

    let data = null;
    for (let i = 0; i < 900; i += 1) { // up to 30 minutes
      const statusRes = await fetch(`/ingest-video-status/${jobId}`);
      data = await statusRes.json();
      if (!statusRes.ok) {
        throw new Error(data.message || "Failed to fetch ingestion status");
      }
      if (data.status === "done") {
        break;
      }
      if (data.status === "error") {
        throw new Error(data.message || "Ingestion failed");
      }
      await sleep(2000);
    }

    showResult(
      [
        `status: ${data.status || "done"}`,
        `message: ${data.message || ""}`,
        `video_id: ${data.video_id || ""}`,
        `output_file: ${data.output_file || ""}`,
        `used_fallback_transcription: ${String(data.used_fallback_transcription)}`
      ].join("\n")
    );
  } catch (error) {
    showResult(`error: ${error.message}`);
  } finally {
    stopLoading();
    ingestBtn.disabled = false;
  }
});

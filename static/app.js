const captionFile = document.querySelector("#captionFile");
const trainingFile = document.querySelector("#trainingFile");
const captionButton = document.querySelector("#captionButton");
const saveSampleButton = document.querySelector("#saveSampleButton");
const retrainButton = document.querySelector("#retrainButton");
const trainingCaption = document.querySelector("#trainingCaption");
const trainingStatus = document.querySelector("#trainingStatus");
const adminToken = document.querySelector("#adminToken");

function setupDropzone(dropzone, input, label) {
  input.addEventListener("change", () => {
    if (input.files[0]) label.textContent = input.files[0].name;
  });
  ["dragenter", "dragover"].forEach(type => dropzone.addEventListener(type, event => {
    event.preventEventDefault?.();
    dropzone.classList.add("dragging");
  }));
  ["dragleave", "drop"].forEach(type => dropzone.addEventListener(type, () => dropzone.classList.remove("dragging")));
  dropzone.addEventListener("drop", event => {
    event.preventDefault();
    if (event.dataTransfer.files[0]) {
      const transfer = new DataTransfer();
      transfer.items.add(event.dataTransfer.files[0]);
      input.files = transfer.files;
      label.textContent = event.dataTransfer.files[0].name;
      input.dispatchEvent(new Event("change"));
    }
  });
}

setupDropzone(document.querySelector("#captionDropzone"), captionFile, document.querySelector("#captionFileName"));
setupDropzone(document.querySelector("#trainingDropzone"), trainingFile, document.querySelector("#trainingFileName"));

captionFile.addEventListener("change", () => {
  captionButton.disabled = !captionFile.files.length;
});

function trainingFormReady() {
  saveSampleButton.disabled = !(trainingFile.files.length && trainingCaption.value.trim());
}

function adminHeaders() {
  return adminToken.value ? { "X-Admin-Token": adminToken.value } : {};
}
trainingFile.addEventListener("change", trainingFormReady);
trainingCaption.addEventListener("input", trainingFormReady);

async function refreshModel() {
  const response = await fetch("/api/model");
  if (!response.ok) return;
  const data = await response.json();
  document.querySelector("#modelStatus").textContent = data.model.includes("fine-tuned") ? "Fine-tuned model" : "Base model";
  document.querySelector("#sampleCount").textContent = `${data.training_samples} samples`;
  if (data.training?.status !== "idle") {
    trainingStatus.textContent = `${data.training.status}: ${data.training.message}`;
  }
  if (data.training?.status === "running") window.setTimeout(refreshTrainingStatus, 3000);
}

async function refreshTrainingStatus() {
  const response = await fetch("/api/training-status");
  if (!response.ok) return;
  const data = await response.json();
  trainingStatus.textContent = `${data.status}: ${data.message}`;
  if (data.status === "running") window.setTimeout(refreshTrainingStatus, 3000);
  if (data.status === "completed" || data.status === "failed") refreshModel();
}

captionButton.addEventListener("click", async () => {
  captionButton.disabled = true;
  captionButton.textContent = "Generating...";
  const form = new FormData();
  form.append("file", captionFile.files[0]);
  form.append("max_new_tokens", "50");
  try {
    const response = await fetch("/api/caption", { method: "POST", body: form });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Caption generation failed");
    document.querySelector("#captionText").textContent = data.caption;
    document.querySelector("#captionResult").hidden = false;
  } catch (error) {
    document.querySelector("#captionText").textContent = error.message;
    document.querySelector("#captionResult").hidden = false;
  } finally {
    captionButton.disabled = false;
    captionButton.textContent = "Generate caption";
  }
});

saveSampleButton.addEventListener("click", async () => {
  saveSampleButton.disabled = true;
  const form = new FormData();
  form.append("file", trainingFile.files[0]);
  form.append("caption", trainingCaption.value.trim());
  try {
    const response = await fetch("/api/training-samples", {
      method: "POST",
      body: form,
      headers: adminHeaders(),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Could not save sample");
    trainingCaption.value = "";
    trainingFile.value = "";
    document.querySelector("#trainingFileName").textContent = "Select training image";
    trainingStatus.textContent = "Training sample saved.";
    refreshModel();
  } catch (error) {
    trainingStatus.textContent = error.message;
  } finally {
    trainingFormReady();
  }
});

retrainButton.addEventListener("click", async () => {
  retrainButton.disabled = true;
  const form = new FormData();
  form.append("include_dataset", document.querySelector("#includeFlickr").checked ? "true" : "false");
  try {
    const response = await fetch("/api/retrain", {
      method: "POST",
      body: form,
      headers: adminHeaders(),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Could not start retraining");
    trainingStatus.textContent = "running: Fine-tuning started";
    refreshTrainingStatus();
  } catch (error) {
    trainingStatus.textContent = error.message;
  } finally {
    retrainButton.disabled = false;
  }
});

refreshModel();

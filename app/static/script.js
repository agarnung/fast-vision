let detecting = false;
let currentModel = 'yolo';

// Initialize: get current model and update UI
async function init() {
    try {
        const res = await fetch("/get_model");
        const data = await res.json();
        currentModel = data.model;
        document.getElementById("model-select").value = currentModel;
    } catch (error) {
        console.error("Error getting model:", error);
    }
    // Always update UI status (show/hide SAM input)
    updateModelStatus();
}

async function updateUrl() {
    const videoUrl = document.getElementById("video-url").value;
    try {
        const res = await fetch("/set_url", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({ url: videoUrl })
        });

        if (!res.ok) throw new Error("Error setting URL");
        alert("URL updated successfully");
    } catch (error) {
        console.error("Error:", error);
        alert("Failed to update URL");
    }
}

async function switchModel() {
    const modelSelect = document.getElementById("model-select");
    const newModel = modelSelect.value;
    
    try {
        const res = await fetch("/set_model", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({ model: newModel })
        });

        if (!res.ok) throw new Error("Error switching model");
        
        const data = await res.json();
        currentModel = data.model;
        updateModelStatus();
        
        if (detecting) {
            // Restart detection with new model
            stopDetection();
            setTimeout(() => startDetection(), 500);
        }
    } catch (error) {
        console.error("Error:", error);
        alert("Failed to switch model");
        modelSelect.value = currentModel; // Revert selection
    }
}

function updateModelStatus() {
    const statusEl = document.getElementById("model-status");
    const modelName = currentModel === 'yolo' ? 'YOLO' : 'SAM v3';
    statusEl.textContent = `Active: ${modelName}`;
    statusEl.className = `model-status ${currentModel}`;
    
    // Show/hide SAM prompt input based on model
    const samPromptContainer = document.getElementById("sam-prompt-container");
    const startBtn = document.getElementById("start-btn");
    if (currentModel === 'sam') {
        samPromptContainer.style.display = 'flex';
        startBtn.style.display = 'none';
    } else {
        samPromptContainer.style.display = 'none';
        startBtn.style.display = 'inline-block';
    }
}

async function startDetection() {
    if (detecting) return;
    
    // SAM requires text prompt, so don't start continuous detection
    if (currentModel === 'sam') {
        alert("For SAM model, enter a text prompt and click 'Detect'");
        return;
    }

    const videoUrl = document.getElementById("video-url").value;
    try {
        const res = await fetch("/set_url", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({ url: videoUrl })
        });

        if (!res.ok) throw new Error("Error setting URL");

        detecting = true;
        updateFrame(); // Start the loop
    } catch (error) {
        console.error("Error:", error);
        detecting = false;
    }
}

async function detectWithSAM() {
    const prompt = document.getElementById("sam-prompt").value.trim();
    if (!prompt) {
        alert("Please enter a text prompt");
        return;
    }

    if (detecting) {
        stopDetection();
    }

    detecting = true;
    await updateFrameWithPrompt(prompt);
}

async function updateFrame() {
    if (!detecting) return;
    
    // For YOLO, use regular detection
    if (currentModel === 'yolo') {
        await updateFrameWithPrompt(null);
    }
}

async function updateFrameWithPrompt(prompt) {
    if (!detecting && prompt === null) return;

    try {
        const body = prompt ? { prompt: prompt } : {};
        const detectRes = await fetch("/detect", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify(body)
        });
        if (!detectRes.ok) throw new Error("Detection failed");

        const detectData = await detectRes.json();
        
        // Update info panel
        if (detectData.fps) {
            document.getElementById("fps-display").textContent = detectData.fps;
        }
        if (detectData.detections) {
            document.getElementById("detections-count").textContent = detectData.detections.length;
        }

        const imageRes = await fetch("/image");
        if (!imageRes.ok) throw new Error("Image not obtained");

        const blob = await imageRes.blob();
        const img = document.getElementById("video-frame");
        const oldSrc = img.src;
        img.src = URL.createObjectURL(blob);
        
        // Clean up old blob URL to prevent memory leaks
        if (oldSrc && oldSrc.startsWith('blob:')) {
            URL.revokeObjectURL(oldSrc);
        }

        // Only continue loop for YOLO (continuous detection)
        if (currentModel === 'yolo') {
            requestAnimationFrame(updateFrame);
        } else {
            detecting = false; // SAM is one-shot detection
        }
    } catch (error) {
        console.error("Error:", error);
        if (currentModel === 'yolo') {
            setTimeout(updateFrame, 100);  // Try again
        } else {
            detecting = false;
        }
    }
}

function stopDetection() {
    detecting = false;
}

// Initialize on page load
init();

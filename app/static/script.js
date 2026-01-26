let detecting = false;
let currentModel = 'yolo';
let showingResult = false; // Track if we're showing SAM result or live video
let liveVideoInterval = null; // Interval for live video updates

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
    
    // If SAM is selected, start live video immediately
    if (currentModel === 'sam' && !showingResult) {
        setTimeout(() => {
            startLiveVideo();
        }, 300);
    }
}

async function updateUrl() {
    const videoUrl = document.getElementById("video-url").value;
    if (!videoUrl.trim()) {
        alert("Please enter a URL");
        return;
    }
    
    try {
        const res = await fetch("/set_url", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({ url: videoUrl })
        });

        if (!res.ok) throw new Error("Error setting URL");
        
        const data = await res.json();
        if (data.extracted) {
            alert(`✅ URL updated!\n\nOriginal: ${data.original_url}\nExtracted .m3u8: ${data.url}`);
        } else {
            alert("URL updated successfully");
        }
    } catch (error) {
        console.error("Error:", error);
        alert("Failed to update URL: " + error.message);
    }
}

async function switchModel() {
    const modelSelect = document.getElementById("model-select");
    const newModel = modelSelect.value;
    
    // Stop any ongoing processes
    stopLiveVideo();
    if (detecting) {
        stopDetection();
    }
    showingResult = false;
    hideLoadingModal();
    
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
        
        if (currentModel === 'yolo' && detecting) {
            // Restart detection with new model (only for YOLO)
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
    const stopBtn = document.getElementById("stop-btn");
    const watchLiveBtn = document.getElementById("watch-live-btn");
    
    if (currentModel === 'sam') {
        samPromptContainer.style.display = 'flex';
        startBtn.style.display = 'none';
        stopBtn.style.display = 'none'; // Hide Stop Detection in SAM mode
        watchLiveBtn.style.display = showingResult ? 'inline-block' : 'none'; // Show Watch Live only when showing result
        // Start live video if not showing result (always start when switching to SAM)
        if (!showingResult) {
            // Small delay to ensure UI is updated
            setTimeout(() => {
                startLiveVideo();
            }, 100);
        }
    } else {
        samPromptContainer.style.display = 'none';
        startBtn.style.display = 'inline-block';
        stopBtn.style.display = 'inline-block';
        watchLiveBtn.style.display = 'none';
        stopLiveVideo(); // Stop live video when switching to YOLO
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

    // Stop live video
    stopLiveVideo();
    
    // Show loading modal
    showLoadingModal();

    detecting = true;
    showingResult = false; // Will be set to true after result is shown
    
    try {
        await updateFrameWithPrompt(prompt);
        showingResult = true; // Now showing result
        // Show Watch Live button
        const watchLiveBtn = document.getElementById("watch-live-btn");
        watchLiveBtn.style.display = 'inline-block';
    } catch (error) {
        console.error("Error in detectWithSAM:", error);
    } finally {
        hideLoadingModal();
    }
}

function watchLive() {
    showingResult = false;
    const watchLiveBtn = document.getElementById("watch-live-btn");
    watchLiveBtn.style.display = 'none';
    startLiveVideo();
}

function startLiveVideo() {
    // Stop any existing interval
    stopLiveVideo();
    
    // Immediately fetch first frame to show video right away (don't wait for interval)
    (async () => {
        try {
            console.log("📹 Loading initial video frame...");
            const imageRes = await fetch("/image?live=true");
            if (imageRes.ok) {
                const blob = await imageRes.blob();
                console.log(`✅ Received image blob: size=${blob.size} bytes, type=${blob.type}`);
                const img = document.getElementById("video-frame");
                if (!img) {
                    console.error("❌ video-frame element not found!");
                    return;
                }
                const oldSrc = img.src;
                const newSrc = URL.createObjectURL(blob);
                img.src = newSrc;
                console.log(`✅ Image src updated: ${newSrc.substring(0, 50)}...`);
                
                // Clean up old blob URL
                if (oldSrc && oldSrc.startsWith('blob:')) {
                    URL.revokeObjectURL(oldSrc);
                }
                
                // Verify image loaded
                img.onload = () => console.log("✅ Image loaded successfully");
                img.onerror = (e) => console.error("❌ Error loading image:", e);
            } else {
                console.error(`❌ Failed to fetch image: ${imageRes.status} ${imageRes.statusText}`);
            }
        } catch (error) {
            console.error("❌ Error loading initial video frame:", error);
        }
    })();
    
    // Start updating video frame continuously
    liveVideoInterval = setInterval(async () => {
        try {
            const imageRes = await fetch("/image?live=true");
            if (imageRes.ok) {
                const blob = await imageRes.blob();
                if (blob.size === 0) {
                    console.warn("⚠️ Received empty blob");
                    return;
                }
                const img = document.getElementById("video-frame");
                if (!img) {
                    console.error("❌ video-frame element not found!");
                    stopLiveVideo();
                    return;
                }
                const oldSrc = img.src;
                img.src = URL.createObjectURL(blob);
                
                // Clean up old blob URL
                if (oldSrc && oldSrc.startsWith('blob:')) {
                    URL.revokeObjectURL(oldSrc);
                }
            } else {
                console.error(`❌ Failed to fetch image: ${imageRes.status}`);
            }
        } catch (error) {
            console.error("❌ Error updating live video:", error);
        }
    }, 100); // Update every 100ms for smooth video
}

function stopLiveVideo() {
    if (liveVideoInterval) {
        clearInterval(liveVideoInterval);
        liveVideoInterval = null;
    }
}

function showLoadingModal() {
    const modal = document.getElementById("loading-modal");
    modal.style.display = 'flex';
}

function hideLoadingModal() {
    const modal = document.getElementById("loading-modal");
    modal.style.display = 'none';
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
            hideLoadingModal(); // Hide modal when done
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

// Start live video if SAM mode is selected on page load
window.addEventListener('load', () => {
    setTimeout(() => {
        if (currentModel === 'sam' && !showingResult) {
            startLiveVideo();
        }
    }, 500);
});

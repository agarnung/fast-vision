let detecting = false;

async function startDetection() {
    if (detecting) return;

    const videoUrl = document.getElementById("video-url").value;
    try {
        const res = await fetch("/set_url", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({ url: videoUrl })
        });

        if (!res.ok) throw new Error("Error al configurar la URL");

        detecting = true;
        updateFrame(); // Inicia el bucle
    } catch (error) {
        console.error("⛔", error);
        detecting = false;
    }
}

async function updateFrame() {
    if (!detecting) return;

    try {
        const detectRes = await fetch("/detect", { method: "POST" });
        if (!detectRes.ok) throw new Error("Detección fallida");

        const imageRes = await fetch("/image");
        if (!imageRes.ok) throw new Error("Imagen no obtenida");

        const blob = await imageRes.blob();
        const img = document.getElementById("video-frame");
        img.src = URL.createObjectURL(blob);

        requestAnimationFrame(updateFrame);  // Continúa el ciclo
    } catch (error) {
        console.error("🚨", error);
        setTimeout(updateFrame, 100);  // Intenta nuevamente
    }
}

function stopDetection() {
    detecting = false;
}

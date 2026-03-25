const video = document.getElementById("video");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");

async function startCamera() {
    const stream = await navigator.mediaDevices.getUserMedia({ video: true });
    video.srcObject = stream;

    setInterval(sendFrame, 1000); // every 1 second
}

async function sendFrame() {
    const tempCanvas = document.createElement("canvas");
    tempCanvas.width = video.videoWidth;
    tempCanvas.height = video.videoHeight;
    const tempCtx = tempCanvas.getContext("2d");
    tempCtx.drawImage(video, 0, 0);

    const imageData = tempCanvas.toDataURL("image/jpeg");

    const response = await fetch("/predict", {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify({ image: imageData })
    });

    const results = await response.json();

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    results.forEach(face => {
        ctx.strokeStyle = face.label.includes("Mask") ? "green" : "red";
        ctx.lineWidth = 3;
        ctx.strokeRect(face.x, face.y, face.w, face.h);

        ctx.fillStyle = face.label.includes("Mask") ? "green" : "red";
        ctx.font = "20px Arial";
        ctx.fillText(face.label, face.x, face.y - 10);
    });
}
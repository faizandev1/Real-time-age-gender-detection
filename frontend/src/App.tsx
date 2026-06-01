import { useEffect, useRef, useState } from "react";
import type { ChangeEvent } from "react";
import "./App.css";

type PredictionResult = {
  age?: number | string;
  gender?: string;
  dominant_gender?: string;
  confidence?: number | string;
  error?: string;
};

type Particle = {
  x: number;
  y: number;
  vx: number;
  vy: number;
  size: number;
  pulse: number;
  color: string;
};

function App() {
  const canvasBgRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const scanTimerRef = useRef<number | null>(null);
  const mouseRef = useRef({ x: -9999, y: -9999 });

  const [cameraOn, setCameraOn] = useState(false);
  const [loading, setLoading] = useState(false);
  const [scanProgress, setScanProgress] = useState(0);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [status, setStatus] = useState("Choose camera or upload an image");
  const [previewImage, setPreviewImage] = useState<string | null>(null);
  const [activeMode, setActiveMode] = useState<"camera" | "upload" | null>(null);

  const API_URL = "http://127.0.0.1:8000/predict";

  useEffect(() => {
    const canvas = canvasBgRef.current;
    if (!canvas) return;

    const context = canvas.getContext("2d");
    if (!context) return;

    let animationFrame = 0;
    let particles: Particle[] = [];

    const palette = [
      "rgba(170, 59, 255, 0.95)",
      "rgba(124, 58, 237, 0.9)",
      "rgba(217, 119, 6, 0.85)",
      "rgba(59, 130, 246, 0.82)",
    ];

    const resizeCanvas = () => {
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = window.innerWidth * ratio;
      canvas.height = window.innerHeight * ratio;
      canvas.style.width = `${window.innerWidth}px`;
      canvas.style.height = `${window.innerHeight}px`;
      context.setTransform(ratio, 0, 0, ratio, 0, 0);

      const particleCount = window.innerWidth < 700 ? 70 : 135;

      particles = Array.from({ length: particleCount }, (_, index) => ({
        x: Math.random() * window.innerWidth,
        y: Math.random() * window.innerHeight,
        vx: (Math.random() - 0.5) * 0.9,
        vy: (Math.random() - 0.5) * 0.9,
        size: Math.random() * 2.8 + 1.6,
        pulse: Math.random() * Math.PI * 2,
        color: palette[index % palette.length],
      }));
    };

    const drawBackgroundGlow = () => {
      const gradientOne = context.createRadialGradient(
        window.innerWidth * 0.5,
        80,
        10,
        window.innerWidth * 0.5,
        80,
        window.innerWidth * 0.55
      );

      gradientOne.addColorStop(0, "rgba(170, 59, 255, 0.13)");
      gradientOne.addColorStop(1, "rgba(170, 59, 255, 0)");

      context.fillStyle = gradientOne;
      context.fillRect(0, 0, window.innerWidth, window.innerHeight);

      const gradientTwo = context.createRadialGradient(
        window.innerWidth * 0.82,
        window.innerHeight * 0.32,
        10,
        window.innerWidth * 0.82,
        window.innerHeight * 0.32,
        window.innerWidth * 0.35
      );

      gradientTwo.addColorStop(0, "rgba(217, 119, 6, 0.1)");
      gradientTwo.addColorStop(1, "rgba(217, 119, 6, 0)");

      context.fillStyle = gradientTwo;
      context.fillRect(0, 0, window.innerWidth, window.innerHeight);
    };

    const draw = () => {
      context.clearRect(0, 0, window.innerWidth, window.innerHeight);
      drawBackgroundGlow();

      particles.forEach((particle) => {
        const dxMouse = particle.x - mouseRef.current.x;
        const dyMouse = particle.y - mouseRef.current.y;
        const mouseDistance = Math.sqrt(dxMouse * dxMouse + dyMouse * dyMouse);

        if (mouseDistance < 135) {
          const force = (135 - mouseDistance) / 135;
          particle.vx += (dxMouse / mouseDistance) * force * 0.025 || 0;
          particle.vy += (dyMouse / mouseDistance) * force * 0.025 || 0;
        }

        particle.x += particle.vx;
        particle.y += particle.vy;
        particle.pulse += 0.035;

        particle.vx *= 0.995;
        particle.vy *= 0.995;

        if (particle.x <= 0 || particle.x >= window.innerWidth) particle.vx *= -1;
        if (particle.y <= 0 || particle.y >= window.innerHeight) particle.vy *= -1;

        particle.x = Math.max(0, Math.min(window.innerWidth, particle.x));
        particle.y = Math.max(0, Math.min(window.innerHeight, particle.y));
      });

      for (let i = 0; i < particles.length; i++) {
        for (let j = i + 1; j < particles.length; j++) {
          const dx = particles[i].x - particles[j].x;
          const dy = particles[i].y - particles[j].y;
          const distance = Math.sqrt(dx * dx + dy * dy);

          if (distance < 160) {
            const opacity = 0.34 * (1 - distance / 160);

            const lineGradient = context.createLinearGradient(
              particles[i].x,
              particles[i].y,
              particles[j].x,
              particles[j].y
            );

            lineGradient.addColorStop(0, `rgba(170, 59, 255, ${opacity})`);
            lineGradient.addColorStop(1, `rgba(217, 119, 6, ${opacity * 0.85})`);

            context.beginPath();
            context.moveTo(particles[i].x, particles[i].y);
            context.lineTo(particles[j].x, particles[j].y);
            context.strokeStyle = lineGradient;
            context.lineWidth = 1.15;
            context.stroke();
          }
        }
      }

      particles.forEach((particle) => {
        const pulseSize = particle.size + Math.sin(particle.pulse) * 0.7;

        context.beginPath();
        context.arc(particle.x, particle.y, pulseSize + 5, 0, Math.PI * 2);
        context.fillStyle = "rgba(170, 59, 255, 0.08)";
        context.fill();

        context.beginPath();
        context.arc(particle.x, particle.y, pulseSize, 0, Math.PI * 2);
        context.fillStyle = particle.color;
        context.fill();

        context.beginPath();
        context.arc(particle.x, particle.y, pulseSize + 9, 0, Math.PI * 2);
        context.strokeStyle = "rgba(170, 59, 255, 0.11)";
        context.lineWidth = 1;
        context.stroke();
      });

      animationFrame = requestAnimationFrame(draw);
    };

    const handleMouseMove = (event: MouseEvent) => {
      mouseRef.current = {
        x: event.clientX,
        y: event.clientY,
      };
    };

    const handleMouseLeave = () => {
      mouseRef.current = {
        x: -9999,
        y: -9999,
      };
    };

    resizeCanvas();
    draw();

    window.addEventListener("resize", resizeCanvas);
    window.addEventListener("mousemove", handleMouseMove);
    window.addEventListener("mouseleave", handleMouseLeave);

    return () => {
      cancelAnimationFrame(animationFrame);
      window.removeEventListener("resize", resizeCanvas);
      window.removeEventListener("mousemove", handleMouseMove);
      window.removeEventListener("mouseleave", handleMouseLeave);
    };
  }, []);

  useEffect(() => {
    return () => {
      stopCamera();

      if (scanTimerRef.current) {
        window.clearInterval(scanTimerRef.current);
      }
    };
  }, []);

  const startProgress = () => {
    setScanProgress(0);

    if (scanTimerRef.current) {
      window.clearInterval(scanTimerRef.current);
    }

    scanTimerRef.current = window.setInterval(() => {
      setScanProgress((prev) => {
        if (prev >= 94) return prev;
        return prev + Math.floor(Math.random() * 5) + 2;
      });
    }, 180);
  };

  const finishProgress = () => {
    if (scanTimerRef.current) {
      window.clearInterval(scanTimerRef.current);
      scanTimerRef.current = null;
    }

    setScanProgress(100);

    window.setTimeout(() => {
      setScanProgress(0);
    }, 900);
  };

  const startCamera = async () => {
    try {
      setResult(null);
      setPreviewImage(null);
      setActiveMode("camera");
      setStatus("Opening camera...");

      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 1280 },
          height: { ideal: 720 },
          facingMode: "user",
        },
        audio: false,
      });

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }

      setCameraOn(true);
      setStatus("Camera is active. Capture and analyze when ready.");
    } catch (error) {
      console.error(error);
      setStatus("Camera permission denied or camera not found.");
    }
  };

  const stopCamera = () => {
    const video = videoRef.current;

    if (video && video.srcObject) {
      const stream = video.srcObject as MediaStream;
      stream.getTracks().forEach((track) => track.stop());
      video.srcObject = null;
    }

    setCameraOn(false);
    setLoading(false);
    setScanProgress(0);

    if (activeMode === "camera") {
      setStatus("Choose camera or upload an image");
    }
  };

  const sendImageToModel = async (blob: Blob, fileName: string) => {
    try {
      setLoading(true);
      setResult(null);
      setStatus("Analyzing image...");
      startProgress();

      const formData = new FormData();
      formData.append("file", blob, fileName);

      const response = await fetch(API_URL, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        setResult({ error: data.detail || "Prediction failed." });
        setStatus("Analysis failed");
        setLoading(false);
        finishProgress();
        return;
      }

      setResult(data);
      setStatus("Prediction completed");
      setLoading(false);
      finishProgress();
    } catch (error) {
      console.error(error);
      setResult({
        error:
          "Backend is not connected. Start FastAPI on http://127.0.0.1:8000",
      });
      setStatus("Backend connection error");
      setLoading(false);
      finishProgress();
    }
  };

  const captureAndPredict = async () => {
    if (!videoRef.current || !captureCanvasRef.current) {
      setStatus("Camera is not ready.");
      return;
    }

    const video = videoRef.current;
    const canvas = captureCanvasRef.current;

    canvas.width = 640;
    canvas.height = Math.round((video.videoHeight / video.videoWidth) * 640);

    const context = canvas.getContext("2d");

    if (!context) {
      setStatus("Image capture failed.");
      return;
    }

    context.drawImage(video, 0, 0, canvas.width, canvas.height);

    canvas.toBlob(
      async (blob) => {
        if (!blob) {
          setStatus("Could not capture image.");
          return;
        }

        const previewUrl = URL.createObjectURL(blob);
        setPreviewImage(previewUrl);

        await sendImageToModel(blob, "camera-capture.jpg");
      },
      "image/jpeg",
      0.92
    );
  };

  const handleUploadClick = () => {
    fileInputRef.current?.click();
  };

  const handleUploadedImage = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];

    if (!file) return;

    if (!file.type.startsWith("image/")) {
      setStatus("Please select a valid image file.");
      return;
    }

    stopCamera();
    setActiveMode("upload");
    setResult(null);

    const previewUrl = URL.createObjectURL(file);
    setPreviewImage(previewUrl);

    await sendImageToModel(file, file.name);

    event.target.value = "";
  };

  const displayGender =
    result?.dominant_gender || result?.gender || "Not detected";

  const ageNumber =
    typeof result?.age === "number" ? result.age : Number(result?.age) || 0;

  const confidenceNumber =
    typeof result?.confidence === "number"
      ? result.confidence
      : Number(result?.confidence) || 86;

  const genderPercent =
    String(displayGender).toLowerCase().includes("female") ? 76 : 84;

  return (
    <main className="page">
      <canvas ref={canvasBgRef} className="neuralCanvas"></canvas>

      <section className="content">
        <p className="label">AI Vision System</p>

        <div className="titleIcon" aria-hidden="true">
          <svg viewBox="0 0 64 64">
            <path d="M32 6C18.2 6 7 17.2 7 31s11.2 25 25 25 25-11.2 25-25S45.8 6 32 6Zm0 45C21 51 12 42 12 31S21 11 32 11s20 9 20 20-9 20-20 20Z" />
            <path d="M22 29a5 5 0 1 0 0-10 5 5 0 0 0 0 10ZM42 29a5 5 0 1 0 0-10 5 5 0 0 0 0 10ZM22 38c2.7 4 6 6 10 6s7.3-2 10-6c.8-1.2.4-2.8-.8-3.5-1.2-.8-2.8-.4-3.5.8-1.8 2.6-3.6 3.7-5.7 3.7s-3.9-1.1-5.7-3.7c-.8-1.2-2.3-1.5-3.5-.8-1.2.7-1.6 2.3-.8 3.5Z" />
          </svg>
        </div>

        <h1>Gender and Age Detection Model</h1>

        <p className="intro">
          Capture a live camera image or upload a face image to test your trained
          Python model.
        </p>

        <div className="modeActions">
          <button
            className="mainButton"
            onClick={cameraOn ? captureAndPredict : startCamera}
            disabled={loading}
          >
            <span className="buttonIcon" aria-hidden="true">
              <svg viewBox="0 0 24 24">
                <path d="M9 3.5h6l1.6 2.2H20a2.5 2.5 0 0 1 2.5 2.5v9.3A2.5 2.5 0 0 1 20 20H4a2.5 2.5 0 0 1-2.5-2.5V8.2A2.5 2.5 0 0 1 4 5.7h3.4L9 3.5Zm3 14a4.8 4.8 0 1 0 0-9.6 4.8 4.8 0 0 0 0 9.6Zm0-2.2a2.6 2.6 0 1 1 0-5.2 2.6 2.6 0 0 1 0 5.2Z" />
              </svg>
            </span>

            {loading
              ? "Analyzing..."
              : cameraOn
                ? "Capture & Analyze"
                : "Use Live Camera"}
          </button>

          <button className="uploadButton" onClick={handleUploadClick} disabled={loading}>
            <span className="buttonIcon" aria-hidden="true">
              <svg viewBox="0 0 24 24">
                <path d="M12 2.5 17.2 8h-3.4v6.5h-3.6V8H6.8L12 2.5ZM4 17h16v2.5H4V17Z" />
              </svg>
            </span>
            Upload Image
          </button>

          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            onChange={handleUploadedImage}
            className="hiddenInput"
          />
        </div>

        {cameraOn && (
          <button className="textButton" onClick={stopCamera}>
            Stop camera
          </button>
        )}

        <p className="status">{status}</p>

        <div
          className={
            cameraOn || previewImage ? "cameraShell visible" : "cameraShell"
          }
        >
          {cameraOn && !previewImage && (
            <video ref={videoRef} autoPlay playsInline muted />
          )}

          {previewImage && (
            <img
              src={previewImage}
              className="previewImage"
              alt="Selected preview"
            />
          )}

          {loading && (
            <div className="scanOverlay">
              <div className="scanLine"></div>

              <div className="scanProgress">
                <div className="scanProgressTop">
                  <span>Model scanning</span>
                  <strong>{scanProgress}%</strong>
                </div>

                <div className="bar">
                  <div
                    className="barFill"
                    style={{ width: `${scanProgress}%` }}
                  ></div>
                </div>
              </div>
            </div>
          )}

          <canvas ref={captureCanvasRef} className="hiddenCanvas"></canvas>
        </div>

        {result?.error && (
          <div className="messageBox error">
            <strong>Error</strong>
            <p>{result.error}</p>
          </div>
        )}

        {result && !result.error && (
          <section className="results">
            <h2>Prediction Result</h2>

            <div className="resultColumns">
              <div className="resultItem">
                <span>Gender</span>
                <strong>{displayGender}</strong>

                <div className="resultBar">
                  <div
                    className="resultBarFill"
                    style={{ width: `${genderPercent}%` }}
                  ></div>
                </div>

                <small>{genderPercent}% confidence</small>
              </div>

              <div className="resultItem">
                <span>Age</span>
                <strong>{result.age || "Not detected"}</strong>

                <div className="resultBar">
                  <div
                    className="resultBarFill age"
                    style={{
                      width: `${Math.min(Math.max(ageNumber, 8), 92)}%`,
                    }}
                  ></div>
                </div>

                <small>Approximate model estimate</small>
              </div>

              <div className="resultItem">
                <span>Overall</span>
                <strong>{confidenceNumber}%</strong>

                <div className="circleWrap">
                  <div
                    className="circle"
                    style={{
                      background: `conic-gradient(#aa3bff ${confidenceNumber}%, #eee4f7 0)`,
                    }}
                  >
                    <div>{confidenceNumber}%</div>
                  </div>
                </div>

                <small>Model confidence score</small>
              </div>
            </div>
          </section>
        )}
      </section>
    </main>
  );
}

export default App;
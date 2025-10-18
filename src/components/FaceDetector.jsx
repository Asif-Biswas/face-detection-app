import React, { useState, useRef, useEffect, useCallback } from 'react';
import * as faceapi from 'face-api.js';
import { Camera, CheckCircle, XCircle, AlertCircle } from 'lucide-react';

const FaceDetector = () => {
  const [modelsLoaded, setModelsLoaded] = useState(false);
  const [loading, setLoading] = useState(true);
  const [capturing, setCapturing] = useState(false);
  const [status, setStatus] = useState('');
  const [detectedFace, setDetectedFace] = useState(null);
  const [base64Image, setBase64Image] = useState(null);
  
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);

  useEffect(() => {
    loadModels();
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach(track => track.stop());
      }
    };
  }, []);

  const loadModels = async () => {
    try {
      setStatus('Loading face detection models...');
      const MODEL_URL = '/models';
      
      await Promise.all([
        faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_URL),
        faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_URL),
        faceapi.nets.faceRecognitionNet.loadFromUri(MODEL_URL)
      ]);
      
      setModelsLoaded(true);
      setLoading(false);
      setStatus('Models loaded. Click "Start Camera" to begin.');
    } catch (error) {
      setStatus('Error loading models: ' + error.message + '. Models will be downloaded from CDN.');
      // Fallback to CDN
      try {
        const CDN_URL = 'https://cdn.jsdelivr.net/npm/@vladmandic/face-api/model';
        await Promise.all([
          faceapi.nets.tinyFaceDetector.loadFromUri(CDN_URL),
          faceapi.nets.faceLandmark68Net.loadFromUri(CDN_URL),
          faceapi.nets.faceRecognitionNet.loadFromUri(CDN_URL)
        ]);
        setModelsLoaded(true);
        setLoading(false);
        setStatus('Models loaded from CDN. Click "Start Camera" to begin.');
      } catch (cdnError) {
        setStatus('Error loading models from CDN: ' + cdnError.message);
        setLoading(false);
      }
    }
  };

  const startCamera = async () => {
    try {
      setStatus('Requesting camera access...');
      
      // Check if mediaDevices is supported
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error('Camera API not supported in this browser');
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        video: { 
          width: { ideal: 640 }, 
          height: { ideal: 480 }, 
          facingMode: 'user' 
        },
        audio: false
      });
      
      streamRef.current = stream;
      
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        
        // Wait for video to be ready before starting playback
        videoRef.current.onloadedmetadata = () => {
          videoRef.current.play().then(() => {
            setCapturing(true);
            setStatus('Camera started. Position your face in the frame.');
          }).catch((playError) => {
            console.error('Error playing video:', playError);
            setStatus('Error starting video playback: ' + playError.message);
          });
        };
        
        videoRef.current.onerror = (videoError) => {
          console.error('Video error:', videoError);
          setStatus('Video error occurred');
        };
      }
    } catch (error) {
      console.error('Camera access error:', error);
      let errorMessage = 'Error accessing camera: ';
      
      if (error.name === 'NotAllowedError') {
        errorMessage += 'Camera access denied. Please allow camera permissions and try again.';
      } else if (error.name === 'NotFoundError') {
        errorMessage += 'No camera found. Please connect a camera and try again.';
      } else if (error.name === 'NotReadableError') {
        errorMessage += 'Camera is already in use by another application.';
      } else if (error.name === 'OverconstrainedError') {
        errorMessage += 'Camera constraints cannot be satisfied.';
      } else {
        errorMessage += error.message;
      }
      
      setStatus(errorMessage);
    }
  };

  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCapturing(false);
    setStatus('Camera stopped.');
  };

  const isFaceFullyVisible = (detection, videoWidth, videoHeight) => {
    const { x, y, width, height } = detection.box;
    
    const margin = 20;
    const minFaceSize = 100;
    const maxFaceRatio = 0.8;
    
    if (width < minFaceSize || height < minFaceSize) {
      return { valid: false, reason: 'Face too small. Move closer.' };
    }
    
    if (width > videoWidth * maxFaceRatio || height > videoHeight * maxFaceRatio) {
      return { valid: false, reason: 'Face too close. Move back.' };
    }
    
    if (x < margin || y < margin || 
        x + width > videoWidth - margin || 
        y + height > videoHeight - margin) {
      return { valid: false, reason: 'Face not fully in frame.' };
    }
    
    return { valid: true, reason: 'Face detected and fully visible!' };
  };

  const detectFace = useCallback(async () => {
    if (!modelsLoaded || !videoRef.current || !canvasRef.current) return null;

    const video = videoRef.current;
    const canvas = canvasRef.current;

    // Check if video is ready
    if (video.readyState !== video.HAVE_ENOUGH_DATA) return null;

    try {
      // Detect face with landmarks
      const detections = await faceapi
        .detectSingleFace(video, new faceapi.TinyFaceDetectorOptions())
        .withFaceLandmarks();

      if (detections) {
        const displaySize = { width: video.videoWidth, height: video.videoHeight };
        const resizedDetections = faceapi.resizeResults(detections, displaySize);
        
        const validation = isFaceFullyVisible(
          resizedDetections.detection,
          video.videoWidth,
          video.videoHeight
        );
        
        setDetectedFace(resizedDetections);
        setStatus(validation.reason);

        // Draw on canvas
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        const ctx = canvas.getContext('2d');
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(video, 0, 0);

        // Draw face box
        const { x, y, width, height } = resizedDetections.detection.box;
        ctx.strokeStyle = validation.valid ? '#10b981' : '#ef4444';
        ctx.lineWidth = 3;
        ctx.strokeRect(x, y, width, height);

        // Draw landmarks
        const landmarks = resizedDetections.landmarks.positions;
        ctx.fillStyle = validation.valid ? '#10b981' : '#ef4444';
        landmarks.forEach(point => {
          ctx.beginPath();
          ctx.arc(point.x, point.y, 2, 0, 2 * Math.PI);
          ctx.fill();
        });

        if (validation.valid) {
          const base64 = canvas.toDataURL('image/jpeg', 0.9);
          setBase64Image(base64);
          return base64;
        }
      } else {
        setStatus('No face detected. Position your face in the frame.');
        setDetectedFace(null);
        
        // Clear canvas
        const ctx = canvas.getContext('2d');
        ctx.clearRect(0, 0, canvas.width, canvas.height);
      }
    } catch (error) {
      console.error('Detection error:', error);
      setStatus('Detection error: ' + error.message);
    }

    return null;
  }, [modelsLoaded]);

  const captureImage = async () => {
    const result = await detectFace();
    if (result) {
      console.log('Valid face captured! Base64:', result.substring(0, 50) + '...');
    }
  };

  useEffect(() => {
    if (!capturing || !modelsLoaded) return;

    const interval = setInterval(() => {
      detectFace();
    }, 100);

    return () => clearInterval(interval);
  }, [capturing, modelsLoaded, detectFace]);

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 to-indigo-100 p-8">
      <div className="max-w-4xl mx-auto">
        <div className="bg-white rounded-2xl shadow-xl p-8">
          <h1 className="text-3xl font-bold text-gray-800 mb-2 flex items-center gap-3">
            <Camera className="text-indigo-600" />
            Face Detection
          </h1>
          <p className="text-gray-600 mb-6">
            Detects and validates human faces, returning base64 only when face is fully visible
          </p>

          <div className="mb-6">
            <div className={`flex items-center gap-2 p-4 rounded-lg ${
              detectedFace && status.includes('fully visible') 
                ? 'bg-green-50 border border-green-200' 
                : status.includes('Error') 
                ? 'bg-red-50 border border-red-200'
                : 'bg-blue-50 border border-blue-200'
            }`}>
              {detectedFace && status.includes('fully visible') ? (
                <CheckCircle className="text-green-600 flex-shrink-0" />
              ) : status.includes('Error') ? (
                <XCircle className="text-red-600 flex-shrink-0" />
              ) : (
                <AlertCircle className="text-blue-600 flex-shrink-0" />
              )}
              <p className="text-sm font-medium">{status}</p>
            </div>
          </div>

          <div className="relative bg-gray-900 rounded-lg overflow-hidden mb-6" style={{ minHeight: '360px' }}>
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              className="w-full h-auto"
              style={{ display: capturing ? 'block' : 'none' }}
            />
            <canvas
              ref={canvasRef}
              className="absolute top-0 left-0 w-full h-full"
              style={{ display: capturing ? 'block' : 'none' }}
            />
            {!capturing && (
              <div className="flex items-center justify-center h-96">
                <p className="text-gray-400">Camera not started</p>
              </div>
            )}
          </div>

          <div className="flex gap-4">
            <button
              onClick={capturing ? stopCamera : startCamera}
              disabled={loading}
              className={`flex-1 py-3 px-6 rounded-lg font-semibold transition-colors ${
                capturing
                  ? 'bg-red-600 hover:bg-red-700 text-white'
                  : 'bg-indigo-600 hover:bg-indigo-700 text-white'
              } disabled:bg-gray-300 disabled:cursor-not-allowed`}
            >
              {loading ? 'Loading...' : capturing ? 'Stop Camera' : 'Start Camera'}
            </button>
            
            <button
              onClick={captureImage}
              disabled={!capturing || !detectedFace}
              className="flex-1 py-3 px-6 rounded-lg font-semibold bg-green-600 hover:bg-green-700 text-white transition-colors disabled:bg-gray-300 disabled:cursor-not-allowed"
            >
              Capture Face
            </button>
          </div>

          {base64Image && (
            <div className="mt-6 p-4 bg-gray-50 rounded-lg">
              <h3 className="font-semibold text-gray-800 mb-2">Captured Face (Base64):</h3>
              <p className="text-xs text-gray-600 break-all font-mono bg-white p-3 rounded border">
                {base64Image.substring(0, 100)}...
              </p>
              <img src={base64Image} alt="Captured face" className="mt-3 max-w-xs rounded-lg shadow" />
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default FaceDetector;
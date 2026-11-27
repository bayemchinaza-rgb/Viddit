/*
  Viddit: browser-based semantic segmentation with YOLO26m-sem (ONNX)
  and ONNX Runtime Web.
*/

const MODEL_URL = './yolo26m-sem.onnx';
const MODEL_URL_FP16 = './yolo26m-sem-fp16.onnx';
const INPUT_SIZE = 640;
const MAX_IMAGE_SIDE = 1920;
const ORT_WASM_PATH =
  'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.27.0/dist/';

const CLASS_NAMES = [
  'road', 'sidewalk', 'building', 'wall', 'fence', 'pole',
  'traffic light', 'traffic sign', 'vegetation', 'terrain', 'sky',
  'person', 'rider', 'car', 'truck', 'bus', 'train', 'motorcycle', 'bicycle'
];

const CLASS_COLORS = [
  [128, 64, 128], [244, 35, 232], [70, 70, 70], [102, 102, 156],
  [190, 153, 153], [153, 153, 153], [250, 170, 30], [220, 220, 0],
  [107, 142, 35], [152, 251, 152], [70, 130, 180], [220, 20, 60],
  [255, 0, 0], [0, 0, 142], [0, 0, 70], [0, 60, 100], [0, 80, 100],
  [0, 0, 230], [119, 11, 32]
];

/* ---------------------------------------------------------------
   MODEL LOADING
   --------------------------------------------------------------- */

let modelPromise = null;

function getModel() {
  if (!modelPromise) {
    modelPromise = (async () => {
      if (typeof ort === 'undefined') {
        throw new Error(
          'ONNX Runtime could not load. Check your internet connection and refresh.'
        );
      }

      ort.env.wasm.wasmPaths = ORT_WASM_PATH;
      ort.env.wasm.numThreads = 0;
      ort.env.logLevel = 'error';

      let session = null;
      let executionProvider = 'WASM FP32';
      let webGpuReady = false;

      if (typeof navigator !== 'undefined' && navigator.gpu) {
        try {
          webGpuReady = Boolean(await navigator.gpu.requestAdapter());
        } catch (e) {
          webGpuReady = false;
        }
      }

      if (webGpuReady) {
        ort.env.webgpu.powerPreference = 'high-performance';

        const webGpuModels = [
          { url: MODEL_URL_FP16, label: 'WebGPU FP16' },
          { url: MODEL_URL, label: 'WebGPU FP32' }
        ];

        for (const candidate of webGpuModels) {
          try {
            session = await ort.InferenceSession.create(
              candidate.url,
              { executionProviders: ['webgpu', 'wasm'] }
            );
            executionProvider = candidate.label;
            break;
          } catch (e) {
            console.warn(`${candidate.label} session unavailable.`, e);
          }
        }
      }

      if (!session) {
        ort.env.wasm.proxy = true;
        session = await ort.InferenceSession.create(
          MODEL_URL,
          { executionProviders: ['wasm'] }
        );
        executionProvider = 'WASM FP32';
      }

      return {
        session,
        inputName: session.inputNames[0],
        outputNames: session.outputNames,
        executionProvider
      };
    })();

    modelPromise.catch(() => {
      modelPromise = null;
    });
  }

  return modelPromise;
}

/* ---------------------------------------------------------------
   IMAGE PREPROCESSING
   --------------------------------------------------------------- */

const prepCanvas = document.createElement('canvas');
prepCanvas.width = INPUT_SIZE;
prepCanvas.height = INPUT_SIZE;

const prepCtx = prepCanvas.getContext('2d', {
  willReadFrequently: true
});

const inputBuffer = new Float32Array(
  3 * INPUT_SIZE * INPUT_SIZE
);

function sourceSize(src) {
  if (src instanceof HTMLVideoElement) {
    return [src.videoWidth, src.videoHeight];
  }

  return [
    src.naturalWidth || src.width,
    src.naturalHeight || src.height
  ];
}

function preprocess(src) {
  const [sw, sh] = sourceSize(src);

  if (!sw || !sh) {
    throw new Error('The input image or video frame is not ready.');
  }

  const scale = Math.min(
    INPUT_SIZE / sw,
    INPUT_SIZE / sh
  );

  const nw = Math.round(sw * scale);
  const nh = Math.round(sh * scale);

  const dx = Math.floor((INPUT_SIZE - nw) / 2);
  const dy = Math.floor((INPUT_SIZE - nh) / 2);

  prepCtx.fillStyle = 'rgb(114,114,114)';
  prepCtx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);

  prepCtx.drawImage(
    src, 0, 0, sw, sh,
    dx, dy, nw, nh
  );

  const { data } = prepCtx.getImageData(
    0, 0, INPUT_SIZE, INPUT_SIZE
  );

  const plane = INPUT_SIZE * INPUT_SIZE;

  for (let i = 0, j = 0; i < plane; i++, j += 4) {
    inputBuffer[i] = data[j] / 255;
    inputBuffer[i + plane] = data[j + 1] / 255;
    inputBuffer[i + 2 * plane] = data[j + 2] / 255;
  }

  return { scale, dx, dy, sw, sh };
}

/* ---------------------------------------------------------------
   SEMANTIC OUTPUT DECODING
   --------------------------------------------------------------- */

function postprocess(results, outputNames, meta) {
  const tensor = results[outputNames[0]];
  const dims = tensor.dims;
  const data = tensor.data;

  // YOLO26m-sem exports an already-decoded class map with shape [1, height, width].
  // Keep support for score tensors too, in case a different export is used later.
  if (dims.length === 3 && dims[0] === 1) {
    const height = dims[1];
    const width = dims[2];
    const pixelCount = width * height;
    if (data.length !== pixelCount) {
      throw new Error(`Expected ${pixelCount} semantic class IDs, got ${data.length}.`);
    }

    const classMap = new Uint8Array(pixelCount);
    for (let pixel = 0; pixel < pixelCount; pixel++) {
      const value = Number(data[pixel]);
      const classId = Math.round(value);
      if (
        !Number.isFinite(value) ||
        Math.abs(value - classId) > 0.001 ||
        classId < 0 ||
        classId >= CLASS_NAMES.length
      ) {
        throw new Error(`Invalid Cityscapes class ID ${data[pixel]} at pixel ${pixel}.`);
      }
      classMap[pixel] = classId;
    }

    return {
      classMap,
      width,
      height,
      scale: meta.scale,
      metaDx: meta.dx / meta.scale,
      metaDy: meta.dy / meta.scale
    };
  }

  if (dims.length !== 4 || dims[0] !== 1) {
    throw new Error(`Expected semantic class map [1, height, width] or scores [1, classes, height, width], got [${dims.join(', ')}].`);
  }
  const channelFirst = dims[1] === CLASS_NAMES.length;
  const channels = channelFirst ? dims[1] : dims[3];
  const height = channelFirst ? dims[2] : dims[1];
  const width = channelFirst ? dims[3] : dims[2];
  if (channels !== CLASS_NAMES.length) {
    throw new Error(`Expected ${CLASS_NAMES.length} Cityscapes classes, got ${channels}.`);
  }
  const classMap = new Uint8Array(width * height);
  for (let pixel = 0; pixel < classMap.length; pixel++) {
    let bestClass = 0;
    let bestScore = -Infinity;
    for (let cls = 0; cls < channels; cls++) {
      const index = channelFirst ? cls * classMap.length + pixel : pixel * channels + cls;
      const score = data[index];
      if (score > bestScore) { bestScore = score; bestClass = cls; }
    }
    classMap[pixel] = bestClass;
  }
  return { classMap, width, height, scale: meta.scale, metaDx: meta.dx / meta.scale, metaDy: meta.dy / meta.scale };
}

/* ---------------------------------------------------------------
   INFERENCE
   --------------------------------------------------------------- */

async function predictWithModel(source) {
  const { session, inputName, outputNames, executionProvider } = await getModel();
  const startedAt = performance.now();
  const meta = preprocess(source);
  const tensor = new ort.Tensor('float32', inputBuffer, [1, 3, INPUT_SIZE, INPUT_SIZE]);
  const results = await session.run({ [inputName]: tensor });
  const segmentation = postprocess(results, outputNames, meta);
  return {
    detections: segmentation,
    ms: performance.now() - startedAt,
    executionProvider
  };
}

/* ---------------------------------------------------------------
   SEMANTIC MASK RENDERING
   --------------------------------------------------------------- */

const maskCanvas = document.createElement('canvas');
const maskCtx = maskCanvas.getContext('2d');

function drawDetections(ctx, segmentation, w, h) {
  if (!segmentation || !segmentation.classMap) return;
  const { classMap, width, height, metaDx, metaDy, scale } = segmentation;
  if (maskCanvas.width !== width || maskCanvas.height !== height) {
    maskCanvas.width = width;
    maskCanvas.height = height;
  }
  const pixels = maskCtx.createImageData(width, height);
  for (let i = 0; i < classMap.length; i++) {
    const [r, g, b] = CLASS_COLORS[classMap[i]];
    const p = i * 4;
    pixels.data[p] = r;
    pixels.data[p + 1] = g;
    pixels.data[p + 2] = b;
    pixels.data[p + 3] = 128;
  }
  maskCtx.putImageData(pixels, 0, 0);
  ctx.drawImage(maskCanvas, -metaDx, -metaDy, INPUT_SIZE / scale, INPUT_SIZE / scale);
}

function summarize(segmentation) {
  if (!segmentation || !segmentation.classMap) return 'No segmentation yet.';
  const counts = new Uint32Array(CLASS_NAMES.length);
  for (const cls of segmentation.classMap) counts[cls]++;
  return CLASS_NAMES
    .map((name, index) => ({ name, count: counts[index] }))
    .filter(item => item.count > 0)
    .sort((a, b) => b.count - a.count)
    .slice(0, 5)
    .map(item => item.name)
    .join(', ') || 'No regions found.';
}

function fitStage(stage, vw, vh) {
  if (!stage || !vw || !vh) return;
  stage.style.aspectRatio = `${vw} / ${vh}`;
  stage.style.width = `min(100%, calc(72vh * ${vw / vh}))`;
  stage.style.marginInline = 'auto';
}

function sizeCanvas(canvas, w, h) {
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
}
/* ---------------------------------------------------------------
   PAGE WIRING
   --------------------------------------------------------------- */

function init() {
  const $ = id => document.getElementById(id);
  const setText = (el, msg) => {
    if (el) el.textContent = msg;
  };

  const errMsg = e =>
    e && e.message ? e.message : 'Something went wrong.';

  const modelNote = () =>
    modelPromise
      ? ''
      : 'Loading the model (first time only)... ';

  /* ---------------- IMAGE ---------------- */

  const imageInput = $('imageInput');
  const captureInput = $('captureImageInput');
  const previewContainer = $('previewContainer');
  const resultCanvas = $('resultCanvas');
  const imagePreview = $('imagePreview');
  const detectButton = $('detectButton');
  const resetButton = $('resetButton');
  const fileNameEl = $('fileName');
  const detectionStatus = $('detectionStatus');

  const srcCanvas = document.createElement('canvas');
  let imageBusy = false;

  async function loadImageFile(file) {
    if (!file) return;

    const url = URL.createObjectURL(file);

    try {
      const img = new Image();
      img.src = url;
      await img.decode();

      const k = Math.min(
        1,
        MAX_IMAGE_SIDE /
          Math.max(img.naturalWidth, img.naturalHeight)
      );

      const w = Math.round(img.naturalWidth * k);
      const h = Math.round(img.naturalHeight * k);

      srcCanvas.width = w;
      srcCanvas.height = h;

      srcCanvas.getContext('2d').drawImage(img, 0, 0, w, h);

      resultCanvas.width = w;
      resultCanvas.height = h;

      resultCanvas.getContext('2d').drawImage(
        srcCanvas,
        0,
        0
      );

      imagePreview.hidden = true;
      resultCanvas.hidden = false;
      previewContainer.hidden = false;

      fileNameEl.textContent = file.name || 'Camera picture';
      detectButton.disabled = false;
      resetButton.disabled = false;

      setText(
        detectionStatus,
        'Image ready. Press "Segment image".'
      );
    } catch (e) {
      console.error(e);
      setText(
        detectionStatus,
        'Could not open that image. Try a JPG or PNG.'
      );
      previewContainer.hidden = false;
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  [imageInput, captureInput].forEach(input => {
    if (!input) return;

    input.addEventListener('change', async ev => {
      await loadImageFile(
        ev.target.files && ev.target.files[0]
      );

      ev.target.value = '';
    });
  });

  detectButton.addEventListener('click', async () => {
    if (imageBusy) return;

    imageBusy = true;
    detectButton.disabled = true;

    setText(
      detectionStatus,
      modelNote() + 'Running segmentation...'
    );

    try {
      const { detections, ms, executionProvider } =
        await predictWithModel(srcCanvas);

      const ctx = resultCanvas.getContext('2d');

      ctx.drawImage(srcCanvas, 0, 0);
      drawDetections(
        ctx,
        detections,
        resultCanvas.width,
        resultCanvas.height
      );

      setText(
        detectionStatus,
        `${summarize(detections)} (${Math.round(ms)} ms · ${executionProvider})`
      );
    } catch (e) {
      console.error(e);
      setText(
        detectionStatus,
        'Segmentation failed: ' + errMsg(e)
      );
    } finally {
      imageBusy = false;
      detectButton.disabled = false;
    }
  });

  resetButton.addEventListener('click', () => {
    resultCanvas.getContext('2d').clearRect(
      0, 0, resultCanvas.width, resultCanvas.height
    );

    resultCanvas.hidden = true;
    imagePreview.hidden = true;
    previewContainer.hidden = true;

    detectButton.disabled = true;
    resetButton.disabled = true;

    fileNameEl.textContent = '';
    setText(detectionStatus, 'Ready.');
  });

  /* ---------------- LIVE CAMERA ---------------- */

  const camStartBtn = $('cameraStartButton');
  const camStopBtn = $('cameraStopButton');
  const camShotBtn = $('cameraCaptureButton');

  const camVideo = $('cameraPreview');
  const camCanvas = $('cameraResultCanvas');
  const camStage = $('cameraStage');

  const camWorkspace = $('cameraWorkspace');
  const camStartPanel = $('cameraStartPanel');

  const camPermission = $('cameraPermissionStatus');
  const camStatus = $('cameraDetectionStatus');

  let camStream = null;
  let camRunning = false;
  let camBusy = false;
  let camRaf = 0;
  let camLastDone = 0;
  let camFps = 0;
  let camLast = [];

  async function startCamera() {
    if (
      !navigator.mediaDevices ||
      !navigator.mediaDevices.getUserMedia
    ) {
      setText(
        camPermission,
        'This browser cannot use the camera. Open the site over HTTPS.'
      );
      return;
    }

    camStartBtn.disabled = true;
    setText(camPermission, 'Requesting camera...');

    try {
      camStream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: 'environment' },
          width: { ideal: 1280 },
          height: { ideal: 720 }
        },
        audio: false
      });
    } catch (e) {
      console.error(e);

      setText(
        camPermission,
        e && e.name === 'NotAllowedError'
          ? 'Camera permission was denied. Allow it in browser settings.'
          : 'No camera available: ' + errMsg(e)
      );

      camStartBtn.disabled = false;
      return;
    }

    camVideo.srcObject = camStream;
    camVideo.hidden = false;
    camCanvas.hidden = false;
    camWorkspace.hidden = false;
    camStartPanel.hidden = true;

    camStopBtn.disabled = false;
    camStartBtn.disabled = false;

    const fit = () => fitStage(
      camStage,
      camVideo.videoWidth,
      camVideo.videoHeight
    );

    camVideo.onloadedmetadata = fit;

    try {
      await camVideo.play();
    } catch (e) {
      // The camera video is muted; autoplay may be permitted.
    }

    fit();

    setText(
      camStatus,
      modelNote() + 'Starting live segmentation...'
    );

    camRunning = true;
    camLastDone = 0;
    camFps = 0;

    try {
      await getModel();
    } catch (e) {
      setText(
        camStatus,
        'Could not load the model: ' + errMsg(e)
      );
      camRunning = false;
      return;
    }

    camRaf = requestAnimationFrame(camTick);
  }

  async function camTick() {
    if (!camRunning) return;

    if (
      !camBusy &&
      camVideo.readyState >= 2 &&
      camVideo.videoWidth
    ) {
      camBusy = true;

      try {
        const { detections, ms, executionProvider } =
          await predictWithModel(camVideo);

        if (!camRunning) return;

        const w = camVideo.videoWidth;
        const h = camVideo.videoHeight;

        sizeCanvas(camCanvas, w, h);

        const ctx = camCanvas.getContext('2d');
        ctx.clearRect(0, 0, w, h);

        drawDetections(ctx, detections, w, h);
        camLast = detections;

        const now = performance.now();

        if (camLastDone) {
          const f = 1000 / (now - camLastDone);
          camFps = camFps
            ? camFps * 0.8 + f * 0.2
            : f;
        }

        camLastDone = now;

        setText(
          camStatus,
          `${summarize(detections)} · ${Math.round(ms)} ms · ${camFps.toFixed(1)} fps · ${executionProvider}`
        );
      } catch (e) {
        console.error(e);

        setText(
          camStatus,
          'Segmentation stopped: ' + errMsg(e)
        );

        camRunning = false;
      } finally {
        camBusy = false;
      }
    }

    if (camRunning) {
      camRaf = requestAnimationFrame(camTick);
    }
  }

  function stopCamera() {
    camRunning = false;
    cancelAnimationFrame(camRaf);

    if (camStream) {
      camStream.getTracks().forEach(track => track.stop());
      camStream = null;
    }

    camVideo.srcObject = null;
    camVideo.hidden = true;

    camCanvas.getContext('2d').clearRect(
      0, 0, camCanvas.width, camCanvas.height
    );

    camCanvas.hidden = true;
    camWorkspace.hidden = true;
    camStartPanel.hidden = false;
    camStopBtn.disabled = true;
    camLast = [];

    setText(camPermission, 'Camera off.');
  }

  function captureFromCamera() {
    if (!camStream || camVideo.readyState < 2) {
      setText(camStatus, 'Camera not ready yet.');
      return;
    }

    const w = camVideo.videoWidth;
    const h = camVideo.videoHeight;

    const shot = document.createElement('canvas');
    shot.width = w;
    shot.height = h;

    const ctx = shot.getContext('2d');
    ctx.drawImage(camVideo, 0, 0, w, h);

    drawDetections(ctx, camLast, w, h);

    shot.toBlob(blob => {
      if (!blob) {
        setText(camStatus, 'Could not save the picture.');
        return;
      }

      const a = document.createElement('a');

      a.href = URL.createObjectURL(blob);
      a.download =
        'viddit-' +
        new Date().toISOString().replace(/[:.]/g, '-') +
        '.png';

      document.body.appendChild(a);
      a.click();
      a.remove();

      setTimeout(() => URL.revokeObjectURL(a.href), 1500);

      setText(camStatus, 'Picture saved to your downloads.');
    }, 'image/png');
  }

  camStartBtn.addEventListener('click', startCamera);
  camStopBtn.addEventListener('click', stopCamera);
  camShotBtn.addEventListener('click', captureFromCamera);

  /* ---------------- VIDEO FILE ---------------- */

  const vidInput = $('videoInput');
  const vidWorkspace = $('videoWorkspace');
  const vidName = $('videoFileName');

  const vidVideo = $('videoPreview');
  const vidCanvas = $('videoResultCanvas');
  const vidStage = $('videoStage');

  const vidStatus = $('videoDetectionStatus');

  const vidStartBtn = $('videoDetectButton');
  const vidStopBtn = $('videoStopButton');
  const vidResetBtn = $('videoResetButton');

  let vidURL = null;
  let vidRunning = false;
  let vidBusy = false;
  let vidRaf = 0;
  let vidFrameCallback = 0;
  let vidLastTime = -1;
  let vidLastDone = 0;
  let vidFps = 0;

  const clearVidCanvas = () => {
    vidCanvas.getContext('2d').clearRect(
      0, 0, vidCanvas.width, vidCanvas.height
    );
  };

  vidInput.addEventListener('change', ev => {
    const file = ev.target.files && ev.target.files[0];
    if (!file) return;

    stopVideoDetection();

    if (vidURL) URL.revokeObjectURL(vidURL);

    vidURL = URL.createObjectURL(file);
    vidVideo.src = vidURL;
    vidName.textContent = file.name;

    vidWorkspace.hidden = false;
    vidCanvas.hidden = false;

    vidStartBtn.disabled = true;
    vidResetBtn.disabled = false;
    vidStopBtn.disabled = true;

    setText(vidStatus, 'Loading video...');
    ev.target.value = '';
  });

  vidVideo.addEventListener('loadedmetadata', () => {
    fitStage(
      vidStage,
      vidVideo.videoWidth,
      vidVideo.videoHeight
    );

    vidStartBtn.disabled = false;

    setText(
      vidStatus,
      'Video ready. Press "Start segmentation".'
    );
  });

  vidVideo.addEventListener('error', () => {
    if (vidVideo.getAttribute('src')) {
      setText(
        vidStatus,
        'This browser cannot play that video format. Try MP4 (H.264) or WebM.'
      );
    }
  });

  vidVideo.addEventListener('seeking', clearVidCanvas);

  vidVideo.addEventListener('ended', () => {
    if (vidRunning) {
      stopVideoDetection();
      setText(vidStatus, 'Video finished.');
    }
  });

  async function startVideoDetection() {
    if (vidRunning) return;

    vidRunning = true;
    vidLastTime = -1;
    vidLastDone = 0;
    vidFps = 0;

    vidStartBtn.disabled = true;
    vidStopBtn.disabled = false;

    setText(
      vidStatus,
      modelNote() + 'Starting segmentation...'
    );

    try {
      await getModel();
    } catch (e) {
      setText(
        vidStatus,
        'Could not load the model: ' + errMsg(e)
      );

      stopVideoDetection();
      return;
    }

    if (!vidRunning) return;

    if (vidVideo.ended) {
      vidVideo.currentTime = 0;
    }

    try {
      await vidVideo.play();
    } catch (e) {
      // The user can press play manually if playback is blocked.
    }

    scheduleVideoTick();
  }

  function scheduleVideoTick() {
    if (!vidRunning) return;

    if (typeof vidVideo.requestVideoFrameCallback === 'function') {
      vidFrameCallback = vidVideo.requestVideoFrameCallback(() => {
        void vidTick();
      });
      return;
    }

    vidRaf = requestAnimationFrame(() => {
      void vidTick();
    });
  }

  async function vidTick() {
    if (!vidRunning) return;

    if (
      !vidBusy &&
      vidVideo.readyState >= 2 &&
      vidVideo.currentTime !== vidLastTime
    ) {
      vidBusy = true;
      vidLastTime = vidVideo.currentTime;

      try {
        const { detections, ms, executionProvider } =
          await predictWithModel(vidVideo);

        if (!vidRunning) return;

        const w = vidVideo.videoWidth;
        const h = vidVideo.videoHeight;

        sizeCanvas(vidCanvas, w, h);

        const ctx = vidCanvas.getContext('2d');
        ctx.clearRect(0, 0, w, h);

        drawDetections(ctx, detections, w, h);

        const now = performance.now();

        if (vidLastDone) {
          const f = 1000 / (now - vidLastDone);
          vidFps = vidFps
            ? vidFps * 0.8 + f * 0.2
            : f;
        }

        vidLastDone = now;

        setText(
          vidStatus,
          `${summarize(detections)} · ${Math.round(ms)} ms · ${vidFps.toFixed(1)} fps · ${executionProvider}`
        );
      } catch (e) {
        console.error(e);

        setText(
          vidStatus,
          'Segmentation stopped: ' + errMsg(e)
        );

        stopVideoDetection();
        return;
      } finally {
        vidBusy = false;
      }
    }

    if (vidRunning) {
      scheduleVideoTick();
    }
  }

  function stopVideoDetection() {
    vidRunning = false;
    cancelAnimationFrame(vidRaf);

    if (
      vidFrameCallback &&
      typeof vidVideo.cancelVideoFrameCallback === 'function'
    ) {
      vidVideo.cancelVideoFrameCallback(vidFrameCallback);
      vidFrameCallback = 0;
    }

    vidVideo.playbackRate = 1;
    clearVidCanvas();

    vidStopBtn.disabled = true;

    vidStartBtn.disabled = !(
      vidVideo.getAttribute('src') &&
      vidVideo.readyState >= 1
    );
  }

  vidStartBtn.addEventListener(
    'click',
    startVideoDetection
  );

  vidStopBtn.addEventListener('click', () => {
    stopVideoDetection();
    setText(vidStatus, 'Segmentation stopped.');
  });

  vidResetBtn.addEventListener('click', () => {
    stopVideoDetection();

    vidVideo.pause();
    vidVideo.removeAttribute('src');
    vidVideo.load();

    if (vidURL) {
      URL.revokeObjectURL(vidURL);
      vidURL = null;
    }

    vidWorkspace.hidden = true;
    vidCanvas.hidden = true;
    vidName.textContent = '';

    vidStartBtn.disabled = true;
    vidResetBtn.disabled = true;

    setText(vidStatus, 'Video ready.');
  });

  /* ---------------- WORKSPACE CLEANUP ---------------- */

  document.addEventListener(
    'viddit:workspace-change',
    ev => {
      const workspace = ev.detail && ev.detail.workspace;

      if (workspace !== 'camera' && camStream) {
        stopCamera();
      }

      if (workspace !== 'video' && vidRunning) {
        stopVideoDetection();
        vidVideo.pause();
        setText(vidStatus, 'Segmentation stopped.');
      }
    }
  );
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', init);
} else {
  init();
}

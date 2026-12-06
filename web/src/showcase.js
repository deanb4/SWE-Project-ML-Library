import './style.css';
import { renderNavbar } from './navbar';
import { classifyImage } from './api';

renderNavbar();

//find HTML elements that this script needs to update
const fileInput = document.getElementById('file-input');
//const uploadBox = document.getElementById('upload-box');
const previewSection = document.getElementById('preview-section');
const preview = document.getElementById('preview');
const fileName = document.getElementById('file-name');
const classifyButton = document.getElementById('classify-btn');
const status = document.getElementById('status');
const error = document.getElementById('error');
const results = document.getElementById('results');
const resultsEmpty = document.getElementById('results-empty');
const resultsCount = document.getElementById('results-count');

const drawTab = document.getElementById('draw-tab');
const uploadTab = document.getElementById('upload-tab');
const drawSection = document.getElementById('draw-section');
const uploadSection = document.getElementById('upload-section');
const canvas = document.getElementById('draw-canvas');
const clearButton = document.getElementById('clear-btn');

let selectedFile = null;
let previewURL = null;
let isClassifying = false;
let mode = 'draw';        // 'draw' or 'upload': which input the Classify button sends
let hasDrawing = false;   // true once something is drawn on the canvas

// true when the current mode has something to classify
function hasInput() {
    return mode === 'draw' ? hasDrawing : selectedFile !== null;
}

//---- switching between Draw and Upload ----
drawTab.addEventListener('click', () => setMode('draw'));
uploadTab.addEventListener('click', () => setMode('upload'));

function setMode(newMode) {
    if(isClassifying) return;

    mode = newMode;
    drawTab.classList.toggle('active', mode === 'draw');
    uploadTab.classList.toggle('active', mode === 'upload');
    drawSection.hidden = mode !== 'draw';
    uploadSection.hidden = mode !== 'upload';

    clearError();
    clearResults();
    classifyButton.disabled = !hasInput();
    status.textContent = '';
}

//---- drawing on the canvas ----
const ctx = canvas.getContext('2d');
ctx.lineWidth = 18;        // about as thick as MNIST's pen strokes once the digit is shrunk to 28x28
ctx.lineCap = 'round';     // round ends and corners, so strokes look like a pen
ctx.lineJoin = 'round';
ctx.strokeStyle = '#000';
let lastPoint = null;      // where the pointer was last, null when not drawing

clearCanvas();

function clearCanvas() {
    // white background, so the image sent is black ink on white paper
    ctx.fillStyle = '#fff';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    hasDrawing = false;
}

// The canvas pixel under the pointer. The canvas can be shown smaller than its
// 280x280 pixels (on a phone), so scale from screen size to canvas size.
function canvasPoint(event) {
    const box = canvas.getBoundingClientRect();
    return {
        x: (event.clientX - box.left) * canvas.width / box.width,
        y: (event.clientY - box.top) * canvas.height / box.height,
    };
}

function drawLine(from, to) {
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();
}

// pointer events work the same for a mouse, a finger, and a pen
canvas.addEventListener('pointerdown', (event) => {
    if(isClassifying) return;
    canvas.setPointerCapture(event.pointerId);   // keep drawing even if the pointer leaves the canvas
    lastPoint = canvasPoint(event);
    drawLine(lastPoint, lastPoint);              // a click without moving still draws a dot
});

canvas.addEventListener('pointermove', (event) => {
    if(!lastPoint) return;
    const point = canvasPoint(event);
    drawLine(lastPoint, point);
    lastPoint = point;
});

function stopDrawing() {
    if(!lastPoint) return;
    lastPoint = null;
    hasDrawing = true;
    clearError();
    clearResults();
    classifyButton.disabled = false;
    status.textContent = 'Drawing ready to classify.';
}
canvas.addEventListener('pointerup', stopDrawing);
canvas.addEventListener('pointercancel', stopDrawing);

clearButton.addEventListener('click', () => {
    if(isClassifying) return;
    clearCanvas();
    clearError();
    clearResults();
    classifyButton.disabled = true;
    status.textContent = '';
});

// canvas.toBlob hands back the drawing as a PNG through a callback;
// wrapping it in a Promise lets the click handler simply await it
function canvasToPng() {
    return new Promise((resolve) => canvas.toBlob(resolve, 'image/png'));
}

//---- uploading a file ----

//runs when the user chooses a file in the file picker
fileInput.addEventListener('change', () => {
    const file = fileInput.files?.[0];
    selectImage(file);
});

function selectImage(file) {
    if(isClassifying) return;

    clearError();
    clearResults();

    if(!file) {
        selectedFile = null;
        classifyButton.disabled = true;
        previewSection.hidden = true;
        return;
    }
    if(!file.type.startsWith('image/')) {
        selectedFile = null;
        classifyButton.disabled = true;
        previewSection.hidden = true;
        showError('Please choose an image file.');
        return;
    }

    selectedFile = file;
    classifyButton.disabled = false;
    fileName.textContent = file.name;

    //release the previous temporary preview URL so it does not stay in memory
    if(previewURL) { URL.revokeObjectURL(previewURL); }

    previewURL = URL.createObjectURL(file);
    preview.src = previewURL;
    previewSection.hidden = false;
    status.textContent = 'Image ready to classify.';
}

//runs when user clicks the Classify buttion
classifyButton.addEventListener('click', async () => {
    if(!hasInput()) return;  

    fileInput.disabled = true;
    clearButton.disabled = true;  

    clearError();
    clearResults();
    isClassifying = true;
    fileInput.disabled = true;
    classifyButton.disabled = true;
    classifyButton.textContent = 'Classifying...';
    status.textContent = 'Waiting for model response...';

    try {
        const image = mode === 'draw' ? await canvasToPng() : selectedFile;
        const rankedPredictions = await classifyImage(image);
        renderResults(rankedPredictions);
        status.textContent = 'Classification complete.';
    } catch(problem) {
        const message = problem instanceof Error ? problem.message : 'An unexpected error occured.';
        showError(message);
        status.textContent = 'Classification failed.';
    } finally {
        //button becomes usable again even if request fails
        isClassifying = false;
        fileInput.disabled = false;
        clearButton.disabled = false;
        classifyButton.disabled = !hasInput();
        classifyButton.textContent = 'Classify image';
    }
});

function renderResults(predictions) {
    results.replaceChildren();
    resultsEmpty.hidden = true;
    resultsCount.textContent = `${predictions.length} classes`;

    predictions.forEach((prediction, index) => {
        const item = document.createElement('li');
        item.className = index === 0 ? 'result-item top-result' : 'result-item';

        const topRow = document.createElement('div');
        topRow.className = 'result-top-row';

        const label = document.createElement('span');
        label.className = 'result-label';
        label.textContent = prediction.label;

        if(index === 0) {
            const topTag = document.createElement('span');
            topTag.className = 'top-tag';
            topTag.textContent = 'Top prediction';
            topRow.append(label, topTag);
        } else {
            topRow.append(label);
        }

        const probability = document.createElement('span');
        probability.className = 'result-probability';
        probability.textContent = `${(prediction.prob).toFixed(4)}`;
        topRow.append(probability);

        const barTrack = document.createElement('div');
        barTrack.className = 'bar-track';
        barTrack.setAttribute('aria-label', `${prediction.label}: ${(prediction.prob).toFixed(4)}`)

        const bar = document.createElement('div');
        bar.className = 'bar-fill';
        //clamp visual width to 0-1 in case the backend sends bad values
        const safeProbability = Math.min(1.0, Math.max(0.0, prediction.prob));
        bar.style.width = `${safeProbability * 100}%`;
        barTrack.append(bar);

        item.append(topRow, barTrack);
        results.append(item);
    });
}

function clearResults() {
    results.replaceChildren();
    resultsEmpty.hidden = false;
    resultsCount.textContent = 'No results yet';
}

function showError(message) {
    error.textContent = message;
    error.hidden = false;
}

function clearError() {
    error.textContent = '';
    error.hidden = true;
}

//clean up temporary image URL when page is closed or refresehed
window.addEventListener('beforeunload', () => {
    if(previewURL) { URL.revokeObjectURL(previewURL); }
});
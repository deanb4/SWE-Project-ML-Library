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

let selectedFile = null;
let previewURL = null;
let isClassifying = false;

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
    if(!selectedFile) return;

    clearError();
    clearResults();
    isClassifying = true;
    fileInput.disabled = true;
    classifyButton.disabled = true;
    classifyButton.textContent = 'Classifying...';
    status.textContent = 'Waiting for model response...';

    try {
        const rankedPredictions = await classifyImage(selectedFile);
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
        classifyButton.disabled = !selectedFile;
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
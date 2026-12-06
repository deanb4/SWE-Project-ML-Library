// During `npm run dev` the page comes from Vite (port 5173) and the API from uvicorn (port 8000).
// Deployed, FastAPI serves both from one address, so the path alone is enough.
export const API_URL = import.meta.env.DEV ? "http://localhost:8000/predict" : "/predict";

const USE_MOCK = false; //switch to false when backend exists

// export const CLASS_NAMES = ['class_0', 'class_1', 'class_2', 'class_3',
//     'class_4', 'class_5', 'class_6', 'class_7', 'class_8', 'class_9'];
export const CLASS_NAMES = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'];

/**
 * Classify an image file and return predictions sorted from highest to lowest
 * @param {*} file 
 * @returns an item with shape: { label: string, prob: number }.
 */
export async function classifyImage(file) {
    if (USE_MOCK) return mockPredict(); //use if backend doesn't exist

    // FormData sends the file as multipart/form-data
    const body = new FormData();
    // the field name must match the parameter name in server.py: predict(file: UploadFile)
    body.append('file', file);

    const response = await fetch(API_URL, { method: 'POST', body });

    if (!response.ok) {
        // for a bad image the server explains why, e.g. {"detail": "no digit found in the image"}
        const problem = await response.json().catch(() => ({}));
        const message = typeof problem.detail === 'string' ? problem.detail : `Request failed: ${response.status}`;
        throw new Error(message);
    }

    const { probabilities } = await response.json();
    return toRanked(probabilities);
}

function toRanked(probs) {
    return probs
        .map((p, i) => ({ label: CLASS_NAMES[i], prob: p }))
        .sort((a, b) => b.prob - a.prob);
}

//create fake prediciton results
async function mockPredict() {
    await new Promise(r => setTimeout(r, 500)); // fake latency
    
    const raw = CLASS_NAMES.map(() => Math.random());
    const sum = raw.reduce((a, b) => a + b, 0);
    return toRanked(raw.map(x => x / sum));
}
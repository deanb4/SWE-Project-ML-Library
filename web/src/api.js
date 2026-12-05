export const API_URL = 'https://example.com/api/predict'; //placeholder url
const USE_MOCK = true; //switch to false when backend exists

export const CLASS_NAMES = ['class_0', 'class_1', 'class_2', 'class_3',
    'class_4', 'class_5', 'class_6', 'class_7', 'class_8', 'class_9'];

/**
 * Classify an image file and return predictions sorted from highest to lowest
 * @param {*} file 
 * @returns an item with shape: { label: string, prob: number }.
 */
export async function classifyImage(file) {
    if (USE_MOCK) return mockPredict(); //use if backend doesn't exist

    // FormData sends the file as multipart/form-data
    const body = new FormData();
    body.append('image', file);

    const response = await fetch(API_URL, { method: 'POST', body });

    if (!response.ok) throw new Error(`Request failed: ${response.status}`);

    const probs = await response.json(); // list of numbers
    return toRanked(probs);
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
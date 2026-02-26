import { TFVisorController } from './controllers/TFVisorController.js';
import { TFVisorView } from './views/TFVisorView.js';
import { RecommendationView } from './views/RecommendationView.js';
import { DatasetService } from './services/DatasetService.js';
import Events from './events/events.js';
import { WorkerController } from './controllers/WorkerController.js';

const tfVisorView = new TFVisorView();
const recommendationView = new RecommendationView();

const mlWorker = new Worker('/src/workers/modelTrainingWorker.js', { type: 'module' });
const w = WorkerController.init({
    worker: mlWorker,
    events: Events
});

const datasetService = new DatasetService();
const dataset = await datasetService.getDataset();

const trainBtn       = document.getElementById('trainBtn');
const runBtn         = document.getElementById('runBtn');
const trainingStatus = document.getElementById('trainingStatus');
const trainingLog    = document.getElementById('trainingLog');

const STORAGE_KEY = 'recommendation-ctx';
const savedCtx = localStorage.getItem(STORAGE_KEY);
if (savedCtx) {
    trainingStatus.classList.remove('hidden');
    const el = document.createElement('p');
    el.textContent = 'Loading saved model from storage…';
    trainingLog.appendChild(el);
    w.triggerLoadSavedModel(JSON.parse(savedCtx));
}

trainBtn.addEventListener('click', () => {
    trainingStatus.classList.remove('hidden');
    trainingLog.innerHTML = '';

    const config = {
        epochs:          parseInt(document.getElementById('epochs').value)          || 20,
        batchSize:       parseInt(document.getElementById('batchSize').value)       || 32,
        learningRate:    parseFloat(document.getElementById('learningRate').value)  || 0.001,
        validationSplit: parseFloat(document.getElementById('validationSplit').value) || 0.2,
        optimizer:       document.getElementById('optimizer').value                 || 'adam',
        shuffle:         document.getElementById('shuffle').checked,
    };

    Events.dispatchTrainModel({ users: dataset, config });
});

runBtn.addEventListener('click', () => {
    const f = document.getElementById('customerForm');
    const user = {
        age:                    f.age.value,
        gender:                 f.gender.value,
        location:               f.location.value,
        season:                 f.season.value,
        discount_applied:       f.discount.value,
        previous_purchases:     f.prevPurchases.value,
        payment_method:         f.payment.value,
        frequency_of_purchases: f.frequency.value,
    };
    Events.dispatchRecommend(user);
});

Events.onModelSaved((ctx) => {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(ctx));
});

Events.onModelLoaded(() => {
    runBtn.disabled = false;
    const el = document.createElement('p');
    el.className = 'font-semibold text-indigo-600';
    el.textContent = 'Model restored from storage.';
    trainingLog.appendChild(el);
    trainingLog.scrollTop = trainingLog.scrollHeight;
});

Events.onTrainingComplete(() => {
    runBtn.disabled = false;
    const el = document.createElement('p');
    el.className = 'font-semibold text-green-600';
    el.textContent = 'Training complete. Model saved to storage.';
    trainingLog.appendChild(el);
    trainingLog.scrollTop = trainingLog.scrollHeight;
});

Events.ontfVisLogs((log) => {
    const el = document.createElement('p');
    if (log.message) {
        el.textContent = log.message;
    } else {
        const { epoch, loss, accuracy, valLoss, valAccuracy } = log;
        const val = valLoss != null ? ` | val_loss: ${valLoss.toFixed(4)} val_acc: ${valAccuracy.toFixed(4)}` : '';
        el.textContent = `Epoch ${epoch + 1} — loss: ${loss.toFixed(4)}  acc: ${accuracy.toFixed(4)}${val}`;
    }
    trainingLog.appendChild(el);
    trainingLog.scrollTop = trainingLog.scrollHeight;
});

Events.onRecommendationsReady(({ recommendations }) => {
    recommendationView.render(recommendations);
});

TFVisorController.init({
    tfVisorView,
    events: Events,
});

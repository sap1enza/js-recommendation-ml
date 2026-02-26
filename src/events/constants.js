export const events = {
    userSelected: 'user:selected',
    usersUpdated: 'users:updated',
    purchaseAdded: 'purchase:added',
    purchaseRemoved: 'purchase:remove',
    modelTrain: 'training:train',
    trainingComplete: 'training:complete',

    modelProgressUpdate: 'model:progress-update',
    recommendationsReady: 'recommendations:ready',
    recommend: 'recommend',
    tfVisLogs: 'tfvis:logs',
    tfVisData: 'tfvis:data',
    modelSaved: 'model:saved',
    modelLoaded: 'model:loaded',
}

export const workerEvents = {
    trainingComplete: 'training:complete',
    trainModel: 'train:model',
    recommend: 'recommend',
    trainingLog: 'training:log',
    progressUpdate: 'progress:update',
    tfVisData: 'tfvis:data',
    tfVisLogs: 'tfvis:logs',
    modelSaved: 'model:saved',
    loadSavedModel: 'model:load-saved',
    modelLoaded: 'model:loaded',
}

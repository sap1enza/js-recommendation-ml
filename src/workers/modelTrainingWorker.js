import 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js';
import { workerEvents } from '../events/constants.js';

let _globalCtx = {};
let _model = null;

const EMB_DIMS = {
    item:      16,
    category:  8,
    color:     8,
    season:    4,
    location:  8,
    gender:    4,
    frequency: 4,
};

const MAX_HISTORY = 10;

function makeContext(rows) {
    const uniq = field => [...new Set(rows.map(r => r[field]))];
    const idx  = arr  => Object.fromEntries(arr.map((v, i) => [v, i]));

    const items       = uniq('item_purchased');
    const categories  = uniq('category');
    const colors      = uniq('color');
    const seasons     = uniq('season');
    const locations   = uniq('location');
    const genders     = uniq('gender');
    const frequencies = uniq('frequency_of_purchases');

    const ages  = rows.map(r => parseFloat(r.age));
    const minAge = Math.min(...ages);
    const maxAge = Math.max(...ages);

    return {
        rows,
        items,       itemsIndex:       idx(items),
        categories,  categoriesIndex:  idx(categories),
        colors,      colorsIndex:      idx(colors),
        seasons,     seasonsIndex:     idx(seasons),
        locations,   locationsIndex:   idx(locations),
        genders,     gendersIndex:     idx(genders),
        frequencies, frequenciesIndex: idx(frequencies),
        minAge, maxAge,
    };
}

function buildProductCatalog(rows) {
    const seen = new Set();
    const products = [];
    rows.forEach(r => {
        if (!seen.has(r.item_purchased)) {
            seen.add(r.item_purchased);
            products.push({
                item_purchased: r.item_purchased,
                category: r.category,
                color:    r.color,
                season:   r.season,
            });
        }
    });
    return products;
}

function buildModel(context) {
    const { items, categories, colors, seasons, locations, genders, frequencies } = context;

    const productItemInput     = tf.input({ shape: [1],           dtype: 'int32', name: 'product_item' });
    const productCategoryInput = tf.input({ shape: [1],           dtype: 'int32', name: 'product_category' });
    const productColorInput    = tf.input({ shape: [1],           dtype: 'int32', name: 'product_color' });
    const productSeasonInput   = tf.input({ shape: [1],           dtype: 'int32', name: 'product_season' });

    const userAgeInput       = tf.input({ shape: [1],           name: 'user_age' });
    const userDiscountInput  = tf.input({ shape: [1],           name: 'user_discount' });
    const userGenderInput    = tf.input({ shape: [1],           dtype: 'int32', name: 'user_gender' });
    const userLocationInput  = tf.input({ shape: [1],           dtype: 'int32', name: 'user_location' });
    const userFrequencyInput = tf.input({ shape: [1],           dtype: 'int32', name: 'user_frequency' });
    const userTasteInput     = tf.input({ shape: [MAX_HISTORY], dtype: 'int32', name: 'user_taste' });

    const fl = t => tf.layers.flatten().apply(t);

    const itemEmbLayer = tf.layers.embedding({
        inputDim: items.length, outputDim: EMB_DIMS.item, name: 'item_emb'
    });

    const productItemEmb     = fl(itemEmbLayer.apply(productItemInput));
    const productCategoryEmb = fl(tf.layers.embedding({ inputDim: categories.length,  outputDim: EMB_DIMS.category,  name: 'category_emb'  }).apply(productCategoryInput));
    const productColorEmb    = fl(tf.layers.embedding({ inputDim: colors.length,      outputDim: EMB_DIMS.color,     name: 'color_emb'     }).apply(productColorInput));
    const productSeasonEmb   = fl(tf.layers.embedding({ inputDim: seasons.length,     outputDim: EMB_DIMS.season,    name: 'season_emb'    }).apply(productSeasonInput));

    const userGenderEmb      = fl(tf.layers.embedding({ inputDim: genders.length,     outputDim: EMB_DIMS.gender,    name: 'gender_emb'    }).apply(userGenderInput));
    const userLocationEmb    = fl(tf.layers.embedding({ inputDim: locations.length,   outputDim: EMB_DIMS.location,  name: 'location_emb'  }).apply(userLocationInput));
    const userFrequencyEmb   = fl(tf.layers.embedding({ inputDim: frequencies.length, outputDim: EMB_DIMS.frequency, name: 'frequency_emb' }).apply(userFrequencyInput));

    const tasteEmb  = itemEmbLayer.apply(userTasteInput);          // [batch, MAX_HISTORY, item_dim]
    const tasteMean = tf.layers.globalAveragePooling1d().apply(tasteEmb); // [batch, item_dim]

    const allFeatures = tf.layers.concatenate().apply([
        productItemEmb, productCategoryEmb, productColorEmb, productSeasonEmb,
        userAgeInput, userDiscountInput, userGenderEmb, userLocationEmb, userFrequencyEmb,
        tasteMean,
    ]);

    const d1     = tf.layers.dense({ units: 64, activation: 'relu' }).apply(allFeatures);
    const drop   = tf.layers.dropout({ rate: 0.2 }).apply(d1);
    const d2     = tf.layers.dense({ units: 32, activation: 'relu' }).apply(drop);
    const output = tf.layers.dense({ units: 1,  activation: 'sigmoid' }).apply(d2);

    return tf.model({
        inputs: [
            productItemInput, productCategoryInput, productColorInput, productSeasonInput,
            userAgeInput, userDiscountInput, userGenderInput, userLocationInput, userFrequencyInput,
            userTasteInput,
        ],
        outputs: output,
    });
}

function rowToTasteIndices(row, context) {
    const idx = [context.itemsIndex[row.item_purchased] ?? 0];
    while (idx.length < MAX_HISTORY) idx.push(0);
    return idx;
}

function createTrainingData(context) {
    const { rows, products } = context;

    const productItem = [], productCategory = [], productColor = [], productSeason = [];
    const userAge = [], userDiscount = [], userGender = [], userLocation = [], userFrequency = [];
    const userTaste = [];
    const labels = [];

    rows.forEach(row => {
        const age          = (parseFloat(row.age) - context.minAge) / (context.maxAge - context.minAge);
        const discount     = row.discount_applied === 'Yes' ? 1 : 0;
        const genderIdx    = context.gendersIndex[row.gender] ?? 0;
        const locationIdx  = context.locationsIndex[row.location] ?? 0;
        const frequencyIdx = context.frequenciesIndex[row.frequency_of_purchases] ?? 0;
        const tasteIndices = rowToTasteIndices(row, context);

        products.forEach(product => {
            productItem.push([context.itemsIndex[product.item_purchased] ?? 0]);
            productCategory.push([context.categoriesIndex[product.category] ?? 0]);
            productColor.push([context.colorsIndex[product.color] ?? 0]);
            productSeason.push([context.seasonsIndex[product.season] ?? 0]);

            userAge.push([age]);
            userDiscount.push([discount]);
            userGender.push([genderIdx]);
            userLocation.push([locationIdx]);
            userFrequency.push([frequencyIdx]);
            userTaste.push(tasteIndices);

            labels.push([row.item_purchased === product.item_purchased ? 1 : 0]);
        });
    });

    const total = labels.length;
    return {
        xs: [
            tf.tensor2d(productItem,     [total, 1],           'int32'),
            tf.tensor2d(productCategory, [total, 1],           'int32'),
            tf.tensor2d(productColor,    [total, 1],           'int32'),
            tf.tensor2d(productSeason,   [total, 1],           'int32'),
            tf.tensor2d(userAge,         [total, 1]                   ),
            tf.tensor2d(userDiscount,    [total, 1]                   ),
            tf.tensor2d(userGender,      [total, 1],           'int32'),
            tf.tensor2d(userLocation,    [total, 1],           'int32'),
            tf.tensor2d(userFrequency,   [total, 1],           'int32'),
            tf.tensor2d(userTaste,       [total, MAX_HISTORY], 'int32'),
        ],
        ys: tf.tensor2d(labels, [total, 1]),
    };
}

function makeOptimizer(name, lr) {
    switch (name) {
        case 'sgd':     return tf.train.sgd(lr);
        case 'rmsprop': return tf.train.rmsprop(lr);
        case 'adagrad': return tf.train.adagrad(lr);
        default:        return tf.train.adam(lr);
    }
}

async function trainNeuralNet(model, trainData, config) {
    const { epochs, batchSize, shuffle, validationSplit, optimizer, learningRate } = config;

    model.compile({
        optimizer: makeOptimizer(optimizer, learningRate),
        loss: 'binaryCrossentropy',
        metrics: ['accuracy'],
    });

    await model.fit(trainData.xs, trainData.ys, {
        epochs,
        batchSize,
        shuffle,
        validationSplit,
        callbacks: {
            onTrainBegin: () => postMessage({ type: workerEvents.trainingLog, message: 'Training started...' }),
            onEpochEnd: (epoch, logs) => {
                postMessage({
                    type: workerEvents.trainingLog,
                    epoch,
                    loss: logs.loss,
                    accuracy: logs.acc,
                    valLoss: logs.val_loss,
                    valAccuracy: logs.val_acc,
                });
            },
        },
    });

    return model;
}

function serializeContext(ctx) {
    const { rows, ...rest } = ctx;
    return rest;
}

async function trainModel({ users, config }) {
    const context    = makeContext(users);
    context.products = buildProductCatalog(users);
    _globalCtx = context;

    const model     = buildModel(context);
    const trainData = createTrainingData(context);
    _model = await trainNeuralNet(model, trainData, config);

    await _model.save('indexeddb://recommendation-model');
    postMessage({ type: workerEvents.modelSaved, ctx: serializeContext(_globalCtx) });
    postMessage({ type: workerEvents.trainingComplete });
}

async function loadSavedModel({ ctx }) {
    try {
        _globalCtx = ctx;
        _model = await tf.loadLayersModel('indexeddb://recommendation-model');
        postMessage({ type: workerEvents.modelLoaded });
    } catch (e) {
        console.error('[worker] Could not load saved model:', e.message);
    }
}

function recommend({ user }) {
    if (!_model) return;

    const context  = _globalCtx;
    const products = context.products;
    const n        = products.length;

    const age          = (parseFloat(user.age) - context.minAge) / (context.maxAge - context.minAge);
    const discount     = user.discount_applied === 'Yes' ? 1 : 0;
    const genderIdx    = context.gendersIndex[user.gender] ?? 0;
    const locationIdx  = context.locationsIndex[user.location] ?? 0;
    const frequencyIdx = context.frequenciesIndex[user.frequency_of_purchases] ?? 0;
    const tasteIndices = rowToTasteIndices(user, context);

    const rep = val => Array.from({ length: n }, () => val);

    const inputs = [
        tf.tensor2d(products.map(p => [context.itemsIndex[p.item_purchased]     ?? 0]), [n, 1],           'int32'),
        tf.tensor2d(products.map(p => [context.categoriesIndex[p.category]      ?? 0]), [n, 1],           'int32'),
        tf.tensor2d(products.map(p => [context.colorsIndex[p.color]             ?? 0]), [n, 1],           'int32'),
        tf.tensor2d(products.map(p => [context.seasonsIndex[p.season]           ?? 0]), [n, 1],           'int32'),
        tf.tensor2d(rep([age]),          [n, 1]                   ),
        tf.tensor2d(rep([discount]),     [n, 1]                   ),
        tf.tensor2d(rep([genderIdx]),    [n, 1],           'int32'),
        tf.tensor2d(rep([locationIdx]),  [n, 1],           'int32'),
        tf.tensor2d(rep([frequencyIdx]), [n, 1],           'int32'),
        tf.tensor2d(rep(tasteIndices),   [n, MAX_HISTORY], 'int32'),
    ];

    const scores = Array.from(_model.predict(inputs).dataSync());

    const recommendations = products
        .map((product, i) => ({ ...product, score: scores[i] }))
        .sort((a, b) => b.score - a.score);

    postMessage({ type: workerEvents.recommend, user, recommendations });
}

const handlers = {
    [workerEvents.trainModel]:    trainModel,
    [workerEvents.recommend]:     recommend,
    [workerEvents.loadSavedModel]: loadSavedModel,
};

self.onmessage = e => {
    const { action, ...data } = e.data;
    if (handlers[action]) handlers[action](data);
};

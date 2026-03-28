import tf from "@tensorflow/tfjs-node";

async function trainModel(inputXs, outputYs) {
  const model = tf.sequential();

  model.add(
    tf.layers.dense({ inputShape: [7], units: 80, activation: "relu" }),
  );

  model.add(tf.layers.dense({ units: 3, activation: "softmax" }));

  model.compile({
    optimizer: "adam",
    loss: "categoricalCrossentropy",
    metrics: ["accuracy"],
  });

  await model.fit(inputXs, outputYs, {
    verbose: 0,
    epochs: 100,
    shuffle: true,
    // callbacks: {
    //   onEpochEnd: (epoch, logs) =>
    //     console.log(`Epoch ${epoch}: loss = ${logs.loss}`),
    // },
  });

  return model;
}

async function predict(model, inputTensor) {
  const tfInput = tf.tensor2d(inputTensor);

  const prediction = model.predict(tfInput);

  const predArray = await prediction.array();

  console.log("Predição (probabilidades):", predArray);

  return predArray[0].map((prob, index) => ({
    categoria: labelsNomes[index],
    probabilidade: (prob * 100).toFixed(2) + "%",
  }));
}

// Exemplo de pessoas para treino (cada pessoa com idade, cor e localização)
// const pessoas = [
//     { nome: "Erick", idade: 30, cor: "azul", localizacao: "São Paulo" },
//     { nome: "Ana", idade: 25, cor: "vermelho", localizacao: "Rio" },
//     { nome: "Carlos", idade: 40, cor: "verde", localizacao: "Curitiba" }
// ];

// Vetores de entrada com valores já normalizados e one-hot encoded
// Ordem: [idade_normalizada, azul, vermelho, verde, São Paulo, Rio, Curitiba]
// const tensorPessoas = [
//     [0.33, 1, 0, 0, 1, 0, 0], // Erick
//     [0, 0, 1, 0, 0, 1, 0],    // Ana
//     [1, 0, 0, 1, 0, 0, 1]     // Carlos
// ]

// Usamos apenas os dados numéricos, como a rede neural só entende números.
// tensorPessoasNormalizado corresponde ao dataset de entrada do modelo.
const tensorPessoasNormalizado = [
  [0.33, 1, 0, 0, 1, 0, 0], // Erick
  [0, 0, 1, 0, 0, 1, 0], // Ana
  [1, 0, 0, 1, 0, 0, 1], // Carlos
];

// Labels das categorias a serem previstas (one-hot encoded)
// [premium, medium, basic]
const labelsNomes = ["premium", "medium", "basic"]; // Ordem dos labels
const tensorLabels = [
  [1, 0, 0], // premium - Erick
  [0, 1, 0], // medium - Ana
  [0, 0, 1], // basic - Carlos
];

// Criamos tensores de entrada (xs) e saída (ys) para treinar o modelo
const inputXs = tf.tensor2d(tensorPessoasNormalizado);
const outputYs = tf.tensor2d(tensorLabels);

const model = await trainModel(inputXs, outputYs);

const pessoa = { nome: "Zé", idade: 28, cor: "verde", localizacao: "Curitiba" };

const pessoaTensorNormalizado = [
  [0.2, 0, 0, 1, 0, 0, 1], // Zé
];

const predicoes = await predict(model, pessoaTensorNormalizado);
console.log("Predições:", predicoes);

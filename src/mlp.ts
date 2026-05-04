export type ActivationName = 'sigmoid' | 'relu' | 'tanh';

function sigmoid(x: number): number {
  x = Math.max(-30, Math.min(30, x));
  return 1 / (1 + Math.exp(-x));
}

function relu(x: number): number {
  return Math.max(0, x);
}

function tanhAct(x: number): number {
  return Math.tanh(x);
}

export function getActivationFn(name: ActivationName): (x: number) => number {
  switch (name) {
    case 'sigmoid':
      return sigmoid;
    case 'relu':
      return relu;
    case 'tanh':
      return tanhAct;
    default:
      return sigmoid;
  }
}

export class MLP {
  layerSizes: number[];
  activation: ActivationName = 'sigmoid';
  w1: number[][] = [];
  b1: number[] = [];
  w2: number[][] = [];
  b2: number[] = [];
  w3: number[][] = [];
  b3: number[] = [];

  constructor(layerSizes: number[] = [9, 6, 6, 13]) {
    this.layerSizes = layerSizes.slice();
    this.initWeights();
  }

  setArchitecture(h1: number, h2: number): void {
    this.layerSizes[1] = h1;
    this.layerSizes[2] = h2;
    this.initWeights();
  }

  cycleActivation(): void {
    if (this.activation === 'sigmoid') this.activation = 'relu';
    else if (this.activation === 'relu') this.activation = 'tanh';
    else this.activation = 'sigmoid';
  }

  activationDisplayName(): string {
    return this.activation.charAt(0).toUpperCase() + this.activation.slice(1);
  }

  initWeights(): void {
    const rand = () => (Math.random() - 0.5) * 1.8;
    const [n0, n1, n2, n3] = this.layerSizes;

    this.w1 = [];
    this.b1 = [];
    for (let i = 0; i < n0; i++) {
      const row: number[] = [];
      for (let j = 0; j < n1; j++) row.push(rand());
      this.w1.push(row);
    }
    for (let j = 0; j < n1; j++) this.b1[j] = (Math.random() - 0.5) * 0.8;

    this.w2 = [];
    this.b2 = [];
    for (let i = 0; i < n1; i++) {
      const row: number[] = [];
      for (let j = 0; j < n2; j++) row.push(rand());
      this.w2.push(row);
    }
    for (let j = 0; j < n2; j++) this.b2[j] = (Math.random() - 0.5) * 0.6;

    this.w3 = [];
    this.b3 = [];
    for (let i = 0; i < n2; i++) {
      const row: number[] = [];
      for (let j = 0; j < n3; j++) row.push(rand());
      this.w3.push(row);
    }
    for (let j = 0; j < n3; j++) this.b3[j] = (Math.random() - 0.5) * 0.4;
  }

  forward(inputs: number[]): number[][] {
    const actFunc = getActivationFn(this.activation);
    const [n0, n1, n2, n3] = this.layerSizes;
    const layerActs: number[][] = [inputs.slice()];

    const h1 = new Array(n1).fill(0);
    for (let j = 0; j < n1; j++) {
      let sum = this.b1[j];
      for (let i = 0; i < n0; i++) sum += inputs[i] * this.w1[i][j];
      h1[j] = actFunc(sum);
    }
    layerActs.push(h1);

    const h2 = new Array(n2).fill(0);
    for (let j = 0; j < n2; j++) {
      let sum = this.b2[j];
      for (let i = 0; i < n1; i++) sum += h1[i] * this.w2[i][j];
      h2[j] = actFunc(sum);
    }
    layerActs.push(h2);

    const out = new Array(n3).fill(0);
    for (let j = 0; j < n3; j++) {
      let sum = this.b3[j];
      for (let i = 0; i < n2; i++) sum += h2[i] * this.w3[i][j];
      out[j] = actFunc(sum);
    }
    layerActs.push(out);

    return layerActs;
  }

  weightMatrixForLayer(fromLayer: 0 | 1 | 2): number[][] {
    if (fromLayer === 0) return this.w1;
    if (fromLayer === 1) return this.w2;
    return this.w3;
  }
}

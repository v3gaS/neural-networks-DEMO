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

  /** Flatten weights/biases for evolution / serialization (stable order). */
  toFlat(): number[] {
    const [n0, n1, n2, n3] = this.layerSizes;
    const out: number[] = [];
    for (let i = 0; i < n0; i++) for (let j = 0; j < n1; j++) out.push(this.w1[i][j]);
    for (let j = 0; j < n1; j++) out.push(this.b1[j]);
    for (let i = 0; i < n1; i++) for (let j = 0; j < n2; j++) out.push(this.w2[i][j]);
    for (let j = 0; j < n2; j++) out.push(this.b2[j]);
    for (let i = 0; i < n2; i++) for (let j = 0; j < n3; j++) out.push(this.w3[i][j]);
    for (let j = 0; j < n3; j++) out.push(this.b3[j]);
    return out;
  }

  setFromFlat(flat: number[]): void {
    const [n0, n1, n2, n3] = this.layerSizes;
    const need =
      n0 * n1 +
      n1 +
      n1 * n2 +
      n2 +
      n2 * n3 +
      n3;
    if (flat.length !== need) {
      throw new Error(`Expected ${need} weights, got ${flat.length}`);
    }
    let k = 0;
    for (let i = 0; i < n0; i++) for (let j = 0; j < n1; j++) this.w1[i][j] = flat[k++];
    for (let j = 0; j < n1; j++) this.b1[j] = flat[k++];
    for (let i = 0; i < n1; i++) for (let j = 0; j < n2; j++) this.w2[i][j] = flat[k++];
    for (let j = 0; j < n2; j++) this.b2[j] = flat[k++];
    for (let i = 0; i < n2; i++) for (let j = 0; j < n3; j++) this.w3[i][j] = flat[k++];
    for (let j = 0; j < n3; j++) this.b3[j] = flat[k++];
  }

  clone(): MLP {
    const c = new MLP(this.layerSizes.slice());
    c.activation = this.activation;
    c.setFromFlat(this.toFlat());
    return c;
  }

  serialize(): MLPSerialized {
    return {
      v: 1,
      layerSizes: this.layerSizes.slice(),
      activation: this.activation,
      flat: this.toFlat(),
    };
  }

  static deserialize(data: MLPSerialized): MLP {
    if (data.v !== 1) throw new Error(`Unsupported MLP snapshot version ${data.v}`);
    const m = new MLP(data.layerSizes.slice());
    m.activation = data.activation;
    m.setFromFlat(data.flat);
    return m;
  }

  applySerialized(data: MLPSerialized): void {
    if (data.v !== 1) throw new Error(`Unsupported MLP snapshot version ${data.v}`);
    const [a0, a1, a2, a3] = data.layerSizes;
    if (
      this.layerSizes[0] !== a0 ||
      this.layerSizes[1] !== a1 ||
      this.layerSizes[2] !== a2 ||
      this.layerSizes[3] !== a3
    ) {
      throw new Error('Architecture mismatch when loading brain snapshot');
    }
    this.activation = data.activation;
    this.setFromFlat(data.flat);
  }

  /**
   * One SGD step for one-hot target (imitation). Uses stored pre-activation sums if provided via scratch.
   */
  trainImitationStep(inputs: number[], targetClass: number, lr: number): number {
    const actFunc = getActivationFn(this.activation);
    const actDeriv = getActivationDeriv(this.activation);
    const [n0, n1, n2, n3] = this.layerSizes;

    const z1 = new Array(n1).fill(0);
    const h1 = new Array(n1).fill(0);
    for (let j = 0; j < n1; j++) {
      let sum = this.b1[j];
      for (let i = 0; i < n0; i++) sum += inputs[i] * this.w1[i][j];
      z1[j] = sum;
      h1[j] = actFunc(sum);
    }

    const z2 = new Array(n2).fill(0);
    const h2 = new Array(n2).fill(0);
    for (let j = 0; j < n2; j++) {
      let sum = this.b2[j];
      for (let i = 0; i < n1; i++) sum += h1[i] * this.w2[i][j];
      z2[j] = sum;
      h2[j] = actFunc(sum);
    }

    const z3 = new Array(n3).fill(0);
    const out = new Array(n3).fill(0);
    for (let j = 0; j < n3; j++) {
      let sum = this.b3[j];
      for (let i = 0; i < n2; i++) sum += h2[i] * this.w3[i][j];
      z3[j] = sum;
      out[j] = actFunc(sum);
    }

    let loss = 0;
    const dOut = new Array(n3).fill(0);
    for (let j = 0; j < n3; j++) {
      const t = j === targetClass ? 1 : 0;
      const err = out[j] - t;
      loss += err * err;
      dOut[j] = 2 * err * actDeriv(z3[j]);
    }

    const dH2 = new Array(n2).fill(0);
    for (let i = 0; i < n2; i++) {
      let s = 0;
      for (let j = 0; j < n3; j++) s += dOut[j] * this.w3[i][j];
      dH2[i] = s * actDeriv(z2[i]);
    }

    const dH1 = new Array(n1).fill(0);
    for (let i = 0; i < n1; i++) {
      let s = 0;
      for (let j = 0; j < n2; j++) s += dH2[j] * this.w2[i][j];
      dH1[i] = s * actDeriv(z1[i]);
    }

    for (let j = 0; j < n3; j++) {
      this.b3[j] -= lr * dOut[j];
      for (let i = 0; i < n2; i++) this.w3[i][j] -= lr * dOut[j] * h2[i];
    }
    for (let j = 0; j < n2; j++) {
      this.b2[j] -= lr * dH2[j];
      for (let i = 0; i < n1; i++) this.w2[i][j] -= lr * dH2[j] * h1[i];
    }
    for (let j = 0; j < n1; j++) {
      this.b1[j] -= lr * dH1[j];
      for (let i = 0; i < n0; i++) this.w1[i][j] -= lr * dH1[j] * inputs[i];
    }

    return loss / n3;
  }
}

export interface MLPSerialized {
  v: 1;
  layerSizes: number[];
  activation: ActivationName;
  flat: number[];
}

function sigmoidDerivFromZ(z: number): number {
  const s = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
  return s * (1 - s);
}

function reluDeriv(z: number): number {
  return z > 0 ? 1 : 0;
}

function tanhDeriv(z: number): number {
  const t = Math.tanh(z);
  return 1 - t * t;
}

function getActivationDeriv(name: ActivationName): (z: number) => number {
  switch (name) {
    case 'sigmoid':
      return sigmoidDerivFromZ;
    case 'relu':
      return reluDeriv;
    case 'tanh':
      return tanhDeriv;
    default:
      return sigmoidDerivFromZ;
  }
}

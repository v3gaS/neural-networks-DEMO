import * as THREE from 'three';

/** Layer column layout (same semantics as legacy canvas). */
export function layoutNodes(layerSizes: number[], spreadY = 1.42): THREE.Vector3[][] {
  const layerCount = layerSizes.length;
  const totalWidth = 26;
  const marginX = 2.2;
  const positions: THREE.Vector3[][] = [];

  for (let l = 0; l < layerCount; l++) {
    const n = layerSizes[l];
    const x = -totalWidth / 2 + marginX + (l / (layerCount - 1)) * (totalWidth - 2 * marginX);
    const layerHeight = (n - 1) * spreadY;
    const startY = layerHeight / 2;
    const row: THREE.Vector3[] = [];
    for (let i = 0; i < n; i++) {
      const y = startY - i * spreadY;
      const z = Math.sin(l * 0.65 + i * 0.25) * 0.75;
      row.push(new THREE.Vector3(x, y, z));
    }
    positions.push(row);
  }
  return positions;
}

export function quadControl(p0: THREE.Vector3, p2: THREE.Vector3): THREE.Vector3 {
  const mid = new THREE.Vector3().addVectors(p0, p2).multiplyScalar(0.5);
  const dx = p2.x - p0.x;
  mid.z += Math.sign(dx || 1) * 0.45 + (p2.y - p0.y) * 0.06;
  return mid;
}

export function evalQuadratic(
  p0: THREE.Vector3,
  p1: THREE.Vector3,
  p2: THREE.Vector3,
  t: number,
  target: THREE.Vector3,
): THREE.Vector3 {
  const u = 1 - t;
  return target.set(
    u * u * p0.x + 2 * u * t * p1.x + t * t * p2.x,
    u * u * p0.y + 2 * u * t * p1.y + t * t * p2.y,
    u * u * p0.z + 2 * u * t * p1.z + t * t * p2.z,
  );
}

export interface EdgeVisual {
  p0: THREE.Vector3;
  p1: THREE.Vector3;
  p2: THREE.Vector3;
  flow: number;
  weight: number;
}

export function collectEdges(
  positions: THREE.Vector3[][],
  layerActivations: number[][],
  w1: number[][],
  w2: number[][],
  w3: number[][],
  layerSizes: number[],
  maxEdges = 320,
): EdgeVisual[] {
  const edges: EdgeVisual[] = [];

  const pushLayer = (
    l: number,
    w: number[][],
    srcN: number,
    dstN: number,
  ) => {
    for (let i = 0; i < srcN; i++) {
      for (let j = 0; j < dstN; j++) {
        const weight = w[i][j];
        const flow = layerActivations[l][i] * Math.abs(weight);
        if (flow < 0.04) continue;
        const p0 = positions[l][i];
        const p2 = positions[l + 1][j];
        const p1 = quadControl(p0, p2);
        edges.push({ p0, p1, p2, flow, weight });
      }
    }
  };

  pushLayer(0, w1, layerSizes[0], layerSizes[1]);
  pushLayer(1, w2, layerSizes[1], layerSizes[2]);
  pushLayer(2, w3, layerSizes[2], layerSizes[3]);

  edges.sort((a, b) => b.flow - a.flow);
  return edges.slice(0, maxEdges);
}

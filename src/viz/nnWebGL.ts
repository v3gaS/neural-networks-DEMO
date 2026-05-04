import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import type { MLP } from '../mlp.js';
import type { ActiveSignal } from '../signals.js';
import { collectEdges, evalQuadratic, layoutNodes } from './nnGraph.js';

const SEGMENTS_PER_EDGE = 14;
const MAX_PARTICLES = 64;
const MAX_NEURONS = 9 + 12 + 12 + 13;

export class NeuroNetworkViz {
  private readonly container: HTMLElement;
  private renderer!: THREE.WebGLRenderer;
  private scene!: THREE.Scene;
  private camera!: THREE.PerspectiveCamera;
  private controls!: OrbitControls;
  private composer!: EffectComposer;
  private bloomPass!: UnrealBloomPass;
  private neuronMesh!: THREE.InstancedMesh;
  private edgeLines!: THREE.LineSegments;
  private edgeGeom!: THREE.BufferGeometry;
  private particleGeom!: THREE.BufferGeometry;
  private particles!: THREE.Points;
  private floor!: THREE.Mesh;
  private grid!: THREE.GridHelper;
  private tmp = new THREE.Object3D();
  private tmpColor = new THREE.Color();
  private scratch = new THREE.Vector3();
  private mid = new THREE.Vector3();
  private positionsCache: THREE.Vector3[][] = [];
  private highQuality = true;
  private reducedMotion = false;
  private disposed = false;

  constructor(container: HTMLElement) {
    this.container = container;
    this.init();
  }

  private init(): void {
    const w = this.container.clientWidth || 800;
    const h = this.container.clientHeight || 560;

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(this.getPixelRatio());
    this.renderer.setSize(w, h);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    this.container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x06080f);

    this.camera = new THREE.PerspectiveCamera(42, w / h, 0.1, 200);
    this.camera.position.set(0, 0, 28);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.rotateSpeed = 0.55;
    this.controls.minDistance = 14;
    this.controls.maxDistance = 48;
    this.controls.target.set(0, 0, 0);

    const amb = new THREE.AmbientLight(0x445566, 0.6);
    this.scene.add(amb);
    const dir = new THREE.DirectionalLight(0xaaccff, 0.85);
    dir.position.set(8, 14, 18);
    this.scene.add(dir);
    const rim = new THREE.DirectionalLight(0x00ff9d, 0.25);
    rim.position.set(-12, -6, -4);
    this.scene.add(rim);

    const sphere = new THREE.SphereGeometry(0.42, 28, 28);
    const mat = new THREE.MeshPhysicalMaterial({
      metalness: 0.35,
      roughness: 0.28,
      clearcoat: 0.4,
      emissive: new THREE.Color(0x001a14),
      emissiveIntensity: 0.35,
    });
    this.neuronMesh = new THREE.InstancedMesh(sphere, mat, MAX_NEURONS);
    this.neuronMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.neuronMesh.count = 0;
    this.scene.add(this.neuronMesh);

    this.edgeGeom = new THREE.BufferGeometry();
    const maxVerts = 340 * SEGMENTS_PER_EDGE * 2;
    this.edgeGeom.setAttribute(
      'position',
      new THREE.BufferAttribute(new Float32Array(maxVerts * 3), 3),
    );
    this.edgeGeom.setAttribute(
      'color',
      new THREE.BufferAttribute(new Float32Array(maxVerts * 3), 3),
    );
    const edgeMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.92,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.edgeLines = new THREE.LineSegments(this.edgeGeom, edgeMat);
    this.edgeLines.frustumCulled = false;
    this.scene.add(this.edgeLines);

    this.particleGeom = new THREE.BufferGeometry();
    const pCount = MAX_PARTICLES;
    this.particleGeom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(pCount * 3), 3));
    this.particleGeom.setAttribute('color', new THREE.BufferAttribute(new Float32Array(pCount * 3), 3));
    this.particleGeom.setDrawRange(0, 0);
    const pMat = new THREE.PointsMaterial({
      size: 0.38,
      vertexColors: true,
      transparent: true,
      opacity: 0.95,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      sizeAttenuation: true,
    });
    this.particles = new THREE.Points(this.particleGeom, pMat);
    this.scene.add(this.particles);

    const floorMat = new THREE.MeshStandardMaterial({
      color: 0x0a1018,
      metalness: 0.5,
      roughness: 0.85,
      emissive: new THREE.Color(0x001008),
      emissiveIntensity: 0.2,
    });
    this.floor = new THREE.Mesh(new THREE.PlaneGeometry(48, 32, 1, 1), floorMat);
    this.floor.rotation.x = -Math.PI / 2;
    this.floor.position.y = -9.2;
    this.scene.add(this.floor);

    this.grid = new THREE.GridHelper(44, 44, 0x00ff9d, 0x1a2838);
    this.grid.position.y = -9.15;
    const gm = this.grid.material;
    if (Array.isArray(gm)) {
      gm.forEach((m) => {
        m.transparent = true;
        m.opacity = 0.18;
      });
    } else {
      gm.transparent = true;
      gm.opacity = 0.18;
    }
    this.scene.add(this.grid);

    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloomPass = new UnrealBloomPass(new THREE.Vector2(w, h), 0.42, 0.38, 0.12);
    this.composer.addPass(this.bloomPass);

    this.applyQualitySettings();
  }

  private getPixelRatio(): number {
    const dpr = window.devicePixelRatio || 1;
    if (!this.highQuality) return Math.min(1.25, dpr);
    return Math.min(2, dpr);
  }

  static formatStats(mlp: MLP): string {
    const [a, b, c, d] = mlp.layerSizes;
    return `${a} → ${b} → ${c} → ${d} neurons | ${mlp.activationDisplayName()} activation`;
  }

  setQuality(high: boolean): void {
    this.highQuality = high;
    this.renderer.setPixelRatio(this.getPixelRatio());
    this.applyQualitySettings();
  }

  setReducedMotion(reduced: boolean): void {
    this.reducedMotion = reduced;
    this.controls.autoRotate = !reduced && this.highQuality;
    this.controls.autoRotateSpeed = reduced ? 0 : 0.35;
    this.applyQualitySettings();
  }

  private applyQualitySettings(): void {
    if (this.highQuality && !this.reducedMotion) {
      this.bloomPass.enabled = true;
      this.bloomPass.strength = 0.42;
      this.bloomPass.radius = 0.38;
      this.bloomPass.threshold = 0.12;
    } else if (this.highQuality && this.reducedMotion) {
      this.bloomPass.enabled = true;
      this.bloomPass.strength = 0.22;
      this.bloomPass.radius = 0.25;
      this.bloomPass.threshold = 0.18;
    } else {
      this.bloomPass.enabled = false;
      this.bloomPass.strength = 0;
    }
    (this.particles.material as THREE.PointsMaterial).size = this.highQuality ? 0.38 : 0.28;
  }

  resize(): void {
    const w = this.container.clientWidth || 800;
    const h = this.container.clientHeight || 560;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
    this.composer.setSize(w, h);
    this.bloomPass.setSize(w, h);
  }

  update(mlp: MLP, activations: number[][], signals: ActiveSignal[], time: number): void {
    if (this.disposed) return;

    const ls = mlp.layerSizes;
    this.positionsCache = layoutNodes(ls);
    const pos = this.positionsCache;

    let idx = 0;
    const pushNeuron = (l: number, i: number, act: number, isOut: boolean) => {
      const p = pos[l][i];
      this.tmp.position.copy(p);
      const s = 0.72 + act * 0.55;
      this.tmp.scale.setScalar(s);
      this.tmp.updateMatrix();
      this.neuronMesh.setMatrixAt(idx, this.tmp.matrix);

      const hue = isOut ? 48 - act * 28 : 195 - act * 150;
      this.tmpColor.setHSL(hue / 360, 0.82, 0.38 + act * 0.32);
      this.neuronMesh.setColorAt(idx, this.tmpColor);
      idx++;
    };

    for (let i = 0; i < ls[0]; i++) pushNeuron(0, i, activations[0][i], false);
    for (let i = 0; i < ls[1]; i++) pushNeuron(1, i, activations[1][i], false);
    for (let i = 0; i < ls[2]; i++) pushNeuron(2, i, activations[2][i], false);
    for (let i = 0; i < ls[3]; i++) pushNeuron(3, i, activations[3][i], true);

    this.neuronMesh.count = idx;
    this.neuronMesh.instanceMatrix.needsUpdate = true;
    if (this.neuronMesh.instanceColor) this.neuronMesh.instanceColor.needsUpdate = true;

    const edges = collectEdges(pos, activations, mlp.w1, mlp.w2, mlp.w3, ls, this.highQuality ? 340 : 220);
    const posAttr = this.edgeGeom.getAttribute('position') as THREE.BufferAttribute;
    const colAttr = this.edgeGeom.getAttribute('color') as THREE.BufferAttribute;
    const posArr = posAttr.array as Float32Array;
    const colArr = colAttr.array as Float32Array;
    const v = this.scratch;
    let vIdx = 0;

    const pulse = this.reducedMotion ? 1 : 0.88 + Math.sin(time * 1.4) * 0.12;
    const c0 = new THREE.Color();

    for (let e = 0; e < edges.length; e++) {
      const edge = edges[e];
      const excite = edge.weight > 0;
      const alpha = Math.min(0.95, edge.flow * 0.9 + 0.06) * pulse;
      for (let s = 0; s < SEGMENTS_PER_EDGE; s++) {
        const t0 = s / SEGMENTS_PER_EDGE;
        const t1 = (s + 1) / SEGMENTS_PER_EDGE;
        evalQuadratic(edge.p0, edge.p1, edge.p2, t0, v);
        posArr[vIdx * 3] = v.x;
        posArr[vIdx * 3 + 1] = v.y;
        posArr[vIdx * 3 + 2] = v.z;
        if (excite) c0.setRGB(0.0, 1.0, 0.62).multiplyScalar(alpha);
        else c0.setRGB(1.0, 0.35, 0.42).multiplyScalar(alpha);
        colArr[vIdx * 3] = c0.r;
        colArr[vIdx * 3 + 1] = c0.g;
        colArr[vIdx * 3 + 2] = c0.b;
        vIdx++;

        evalQuadratic(edge.p0, edge.p1, edge.p2, t1, v);
        posArr[vIdx * 3] = v.x;
        posArr[vIdx * 3 + 1] = v.y;
        posArr[vIdx * 3 + 2] = v.z;
        colArr[vIdx * 3] = c0.r;
        colArr[vIdx * 3 + 1] = c0.g;
        colArr[vIdx * 3 + 2] = c0.b;
        vIdx++;
      }
    }
    this.edgeGeom.setDrawRange(0, vIdx);
    posAttr.needsUpdate = true;
    colAttr.needsUpdate = true;

    const pPos = this.particleGeom.getAttribute('position') as THREE.BufferAttribute;
    const pCol = this.particleGeom.getAttribute('color') as THREE.BufferAttribute;
    const pPosArr = pPos.array as Float32Array;
    const pColArr = pCol.array as Float32Array;
    let pi = 0;
    const maxShow = this.highQuality ? MAX_PARTICLES : 28;
    for (let s = 0; s < signals.length && pi < maxShow; s++) {
      const sig = signals[s];
      if (sig.progress > 1.05) continue;
      const l = sig.layer;
      const p0 = pos[l][sig.src];
      const p2 = pos[l + 1][sig.dst];
      this.mid.addVectors(p0, p2).multiplyScalar(0.5);
      const dx = p2.x - p0.x;
      this.mid.z += Math.sign(dx || 1) * 0.45 + (p2.y - p0.y) * 0.06;
      const t = Math.max(0, Math.min(1, sig.progress));
      evalQuadratic(p0, this.mid, p2, t, v);
      pPosArr[pi * 3] = v.x;
      pPosArr[pi * 3 + 1] = v.y;
      pPosArr[pi * 3 + 2] = v.z + 0.08;
      this.tmpColor.setHSL(sig.hue / 360, 1, 0.55 + sig.strength * 0.25);
      pColArr[pi * 3] = this.tmpColor.r;
      pColArr[pi * 3 + 1] = this.tmpColor.g;
      pColArr[pi * 3 + 2] = this.tmpColor.b;
      pi++;
    }
    this.particleGeom.setDrawRange(0, pi);
    pPos.needsUpdate = true;
    pCol.needsUpdate = true;

    this.controls.update();
    this.composer.render();
  }

  dispose(): void {
    this.disposed = true;
    this.controls.dispose();
    this.neuronMesh.geometry.dispose();
    (this.neuronMesh.material as THREE.Material).dispose();
    this.edgeGeom.dispose();
    (this.edgeLines.material as THREE.Material).dispose();
    this.particleGeom.dispose();
    (this.particles.material as THREE.Material).dispose();
    (this.floor.material as THREE.Material).dispose();
    this.floor.geometry.dispose();
    this.composer.dispose();
    this.renderer.dispose();
    if (this.renderer.domElement.parentElement === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}

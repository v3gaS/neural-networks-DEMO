import type { SimState } from '../simulation.js';

const W = 300;

/** High-DPI canvas2D “stage” for the autonomous world (matches simulation coords 0…300). */
export class SimCanvasView {
  private readonly wrap: HTMLElement;
  readonly canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private trail: { x: number; y: number }[] = [];
  private lastAx = 0;
  private lastAy = 0;

  constructor(wrap: HTMLElement) {
    this.wrap = wrap;
    this.canvas = document.createElement('canvas');
    this.canvas.className = 'sim-canvas';
    this.canvas.setAttribute('role', 'img');
    this.canvas.setAttribute('aria-label', 'Top-down simulation of agent, food, water, buddy, and fox');
    wrap.appendChild(this.canvas);
    const ctx = this.canvas.getContext('2d');
    if (!ctx) throw new Error('2D context not available');
    this.ctx = ctx;
    this.resize();
  }

  resize(): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 2.25);
    const css = Math.min(this.wrap.clientWidth || 360, 440);
    this.canvas.width = Math.round(W * dpr);
    this.canvas.height = Math.round(W * dpr);
    this.canvas.style.width = `${css}px`;
    this.canvas.style.height = `${css}px`;
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  draw(s: SimState): void {
    const ctx = this.ctx;
    ctx.save();

    const g = ctx.createLinearGradient(0, 0, 0, W);
    g.addColorStop(0, '#0d1522');
    g.addColorStop(0.45, '#0a1620');
    g.addColorStop(1, '#07120f');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, W, W);

    const rg = ctx.createRadialGradient(W * 0.35, W * 0.4, 20, W * 0.5, W * 0.5, W * 0.72);
    rg.addColorStop(0, '#0f2218');
    rg.addColorStop(1, 'transparent');
    ctx.fillStyle = rg;
    ctx.fillRect(0, 0, W, W);

    ctx.strokeStyle = '#1a283822';
    ctx.lineWidth = 1;
    for (let x = 20; x < W; x += 30) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, W);
      ctx.stroke();
    }
    for (let y = 20; y < W; y += 30) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(W, y);
      ctx.stroke();
    }

    const isNight = s.simTime > 0.65 || s.simTime < 0.15;
    if (isNight) {
      const ng = ctx.createRadialGradient(W * 0.2, W * 0.15, 10, W * 0.5, W * 0.5, W * 0.85);
      ng.addColorStop(0, '#1e3a8a55');
      ng.addColorStop(1, 'transparent');
      ctx.fillStyle = ng;
      ctx.fillRect(0, 0, W, W);
    } else {
      const dg = ctx.createRadialGradient(W * 0.75, W * 0.1, 5, W * 0.55, W * 0.35, W * 0.55);
      dg.addColorStop(0, '#fef08c33');
      dg.addColorStop(1, 'transparent');
      ctx.fillStyle = dg;
      ctx.fillRect(0, 0, W, W);
    }

    const { food, water, fox, buddy, agent } = s;

    const fg = ctx.createRadialGradient(food.x, food.y, 2, food.x, food.y, 28);
    fg.addColorStop(0, '#00ff9d44');
    fg.addColorStop(1, 'transparent');
    ctx.fillStyle = fg;
    ctx.fillRect(food.x - 28, food.y - 28, 56, 56);

    const rings = 3;
    for (let r = 0; r < rings; r++) {
      const phase = (s.simTime * Math.PI * 2 + r * 0.7) % (Math.PI * 2);
      const rad = 8 + r * 5 + Math.sin(phase) * 2;
      ctx.strokeStyle = `rgba(96,165,250,${0.35 - r * 0.08})`;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(water.x, water.y, rad, 0, Math.PI * 2);
      ctx.stroke();
    }

    const wGrad = ctx.createRadialGradient(water.x, water.y, 2, water.x, water.y, 14);
    wGrad.addColorStop(0, '#60a5fa');
    wGrad.addColorStop(0.6, '#2563eb');
    wGrad.addColorStop(1, '#1d4ed8');
    ctx.fillStyle = wGrad;
    ctx.beginPath();
    ctx.arc(water.x, water.y, 11, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#93c5fd';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    const fGrad = ctx.createLinearGradient(food.x - 10, food.y - 10, food.x + 10, food.y + 10);
    fGrad.addColorStop(0, '#34d399');
    fGrad.addColorStop(1, '#059669');
    ctx.beginPath();
    ctx.roundRect(food.x - 9, food.y - 9, 18, 18, 4);
    ctx.fillStyle = fGrad;
    ctx.fill();
    ctx.strokeStyle = '#6ee7b7';
    ctx.lineWidth = 2;
    ctx.stroke();

    const buddyGrad = ctx.createRadialGradient(buddy.x, buddy.y, 2, buddy.x, buddy.y, 14);
    buddyGrad.addColorStop(0, '#c084fc');
    buddyGrad.addColorStop(0.55, '#9333ea');
    buddyGrad.addColorStop(1, '#6b21a8');
    ctx.fillStyle = buddyGrad;
    ctx.beginPath();
    ctx.arc(buddy.x, buddy.y, 9, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#e9d5ff';
    ctx.lineWidth = 1.6;
    ctx.stroke();

    ctx.fillStyle = '#00000033';
    ctx.beginPath();
    ctx.ellipse(fox.x, fox.y + 10, 10, 4, 0, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = '#ff4757';
    ctx.beginPath();
    ctx.moveTo(fox.x, fox.y - 10);
    ctx.lineTo(fox.x - 9, fox.y + 8);
    ctx.lineTo(fox.x + 2, fox.y + 4);
    ctx.lineTo(fox.x + 9, fox.y + 8);
    ctx.closePath();
    ctx.fill();
    ctx.strokeStyle = '#ffb3bc';
    ctx.lineWidth = 1.2;
    ctx.stroke();
    ctx.fillStyle = '#1a0a0a';
    ctx.beginPath();
    ctx.arc(fox.x - 3, fox.y - 2, 1.2, 0, Math.PI * 2);
    ctx.arc(fox.x + 3, fox.y - 2, 1.2, 0, Math.PI * 2);
    ctx.fill();

    const dx = agent.x - this.lastAx;
    const dy = agent.y - this.lastAy;
    if (Math.hypot(dx, dy) > 0.5) {
      this.trail.push({ x: agent.x, y: agent.y });
      if (this.trail.length > 14) this.trail.shift();
      this.lastAx = agent.x;
      this.lastAy = agent.y;
    }
    for (let i = 0; i < this.trail.length; i++) {
      const p = this.trail[i];
      const a = (i / this.trail.length) * 0.22;
      ctx.fillStyle = `rgba(0,255,157,${a})`;
      ctx.beginPath();
      ctx.arc(p.x, p.y, 3 + i * 0.15, 0, Math.PI * 2);
      ctx.fill();
    }

    const agentColor =
      s.internalHealth < 0.3 ? '#9ca3af' : s.internalHunger > 0.85 ? '#fcd34d' : '#f8fafc';
    ctx.fillStyle = agentColor;
    ctx.beginPath();
    ctx.arc(agent.x, agent.y, 10, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#e0e7ff';
    ctx.lineWidth = 2.2;
    ctx.stroke();
    ctx.fillStyle = '#0f172a';
    ctx.beginPath();
    ctx.arc(agent.x + 3, agent.y - 2, 1.5, 0, Math.PI * 2);
    ctx.arc(agent.x - 3, agent.y - 2, 1.5, 0, Math.PI * 2);
    ctx.fill();

    const angle = Math.atan2(agent.vy, agent.vx);
    ctx.strokeStyle = '#00ff9d';
    ctx.lineWidth = 2.8;
    ctx.beginPath();
    ctx.moveTo(agent.x, agent.y);
    ctx.lineTo(agent.x + Math.cos(angle) * 18, agent.y + Math.sin(angle) * 18);
    ctx.stroke();

    ctx.fillStyle = '#e0e7ff';
    ctx.font = '600 10px system-ui, sans-serif';
    ctx.textAlign = 'center';
    if (s.lastAction) {
      ctx.shadowColor = '#000';
      ctx.shadowBlur = 4;
      ctx.fillText(s.lastAction, agent.x, agent.y - 22);
      ctx.shadowBlur = 0;
    }

    if (isNight) {
      ctx.fillStyle = 'rgba(15,23,42,0.25)';
      ctx.fillRect(0, 0, W, W);
    }

    ctx.restore();
  }
}

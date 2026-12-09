import React, { useEffect, useRef } from 'react';

/**
 * Animated cosmic starfield background for the Overview Dashboard.
 *
 * Layered deep-space effect: CSS nebula gradients (blue/violet, restrained)
 * beneath a lightweight Canvas 2D star layer with twinkling, slow drift,
 * subtle pointer parallax, and occasional fading shooting stars.
 *
 * Performance/accessibility contract:
 * - No new particles are created per frame (stars are preallocated once
 *   per resize; a single reusable meteor object is recycled).
 * - requestAnimationFrame is throttled to ~30 fps, paused while the
 *   document is hidden or the layer is off-screen, and fully stopped
 *   (static single frame) under prefers-reduced-motion.
 * - Device pixel ratio is capped and total canvas pixels are budgeted,
 *   so the effect stays cheap on desktop and mobile.
 * - The layer is aria-hidden and pointer-events-none; dashboard content
 *   above it keeps full click/scroll/keyboard behaviour.
 */

interface Star {
  x: number;
  y: number;
  radius: number;
  baseAlpha: number;
  twinkleSpeed: number;
  twinklePhase: number;
  driftX: number; // px per second
  driftY: number; // px per second
  depth: number; // 0 (far) .. 1 (near) — drives size, speed and parallax
  color: string; // rgb triple, alpha applied via globalAlpha
}

interface Meteor {
  active: boolean;
  startTime: number;
  lifeMs: number;
  x: number;
  y: number;
  vx: number; // px per second
  vy: number; // px per second
  length: number;
  nextSpawnAt: number; // performance.now() timestamp
}

function buildStars(width: number, height: number): Star[] {
  const area = width * height;
  const count = Math.max(160, Math.min(650, Math.round(area / 6500)));
  const stars: Star[] = [];
  for (let i = 0; i < count; i += 1) {
    const depth = Math.pow(Math.random(), 1.6); // bias toward far, tiny stars
    const roll = Math.random();
    // Mostly cool white/blue; a few restrained cyan or violet stars.
    const color =
      roll < 0.08 ? '125,225,252' : roll < 0.13 ? '196,181,253' : '226,240,255';
    stars.push({
      x: Math.random() * width,
      y: Math.random() * height,
      radius: 0.5 + depth * 1.4,
      baseAlpha: 0.38 + depth * 0.55,
      twinkleSpeed: 0.4 + Math.random() * 1.4,
      twinklePhase: Math.random() * Math.PI * 2,
      driftX: (Math.random() - 0.5) * (1.5 + depth * 4),
      driftY: (Math.random() - 0.5) * (1 + depth * 2.5),
      depth,
      color,
    });
  }
  return stars;
}

function pickDpr(width: number, height: number): number {
  const raw = Math.min(window.devicePixelRatio || 1, 2);
  const maxPixels = 14_000_000;
  if (width * height * raw * raw <= maxPixels) return raw;
  return Math.max(1, Math.sqrt(maxPixels / Math.max(1, width * height)));
}

export const CosmicStarfield: React.FC = () => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const containerEl = containerRef.current;
    const canvasEl = canvasRef.current;
    if (!containerEl || !canvasEl) return;
    const ctxRaw = canvasEl.getContext('2d');
    if (!ctxRaw) return; // CSS nebula layers still render as the fallback.
    const container: HTMLDivElement = containerEl;
    const canvas: HTMLCanvasElement = canvasEl;
    const ctx: CanvasRenderingContext2D = ctxRaw;

    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
    const finePointer = window.matchMedia('(pointer: fine)');

    let width = 0;
    let height = 0;
    let stars: Star[] = [];
    let rafId = 0;
    let running = false;
    let inViewport = true;
    let lastDrawAt = 0;
    let lastFrameAt = 0;
    let parallaxX = 0;
    let parallaxY = 0;
    let parallaxTargetX = 0;
    let parallaxTargetY = 0;

    const meteor: Meteor = {
      active: false,
      startTime: 0,
      lifeMs: 1200,
      x: 0,
      y: 0,
      vx: 0,
      vy: 0,
      length: 160,
      nextSpawnAt: performance.now() + 6000 + Math.random() * 8000,
    };

    function resize() {
      const rectW = container.clientWidth;
      const rectH = container.clientHeight;
      if (rectW < 2 || rectH < 2) return;
      if (Math.abs(rectW - width) < 2 && Math.abs(rectH - height) < 2 && stars.length) {
        return;
      }
      width = rectW;
      height = rectH;
      const dpr = pickDpr(width, height);
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      stars = buildStars(width, height);
      if (reducedMotion.matches) drawStatic();
    }

    function drawStatic() {
      ctx.clearRect(0, 0, width, height);
      for (const s of stars) {
        ctx.globalAlpha = s.baseAlpha;
        ctx.fillStyle = `rgb(${s.color})`;
        ctx.beginPath();
        ctx.arc(s.x, s.y, s.radius, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.globalAlpha = 1;
    }

    function spawnMeteor(now: number) {
      const goingLeft = Math.random() < 0.5;
      const speed = 380 + Math.random() * 320; // px per second
      const angle = ((goingLeft ? 205 : -25) + (Math.random() - 0.5) * 14) * (Math.PI / 180);
      meteor.active = true;
      meteor.startTime = now;
      meteor.lifeMs = 900 + Math.random() * 500;
      meteor.x = goingLeft ? width * (0.35 + Math.random() * 0.6) : width * (0.05 + Math.random() * 0.4);
      meteor.y = height * Math.random() * 0.35;
      meteor.vx = Math.cos(angle) * speed;
      meteor.vy = Math.abs(Math.sin(angle)) * speed * 0.55;
      meteor.length = 120 + Math.random() * 110;
      meteor.nextSpawnAt = now + meteor.lifeMs + 6000 + Math.random() * 9000;
    }

    function drawMeteor(now: number) {
      if (!meteor.active) return;
      const elapsed = (now - meteor.startTime) / 1000;
      const progress = elapsed * 1000 / meteor.lifeMs;
      if (progress >= 1) {
        meteor.active = false;
        return;
      }
      const headX = meteor.x + meteor.vx * elapsed;
      const headY = meteor.y + meteor.vy * elapsed;
      const vxNorm = meteor.vx / Math.hypot(meteor.vx, meteor.vy);
      const vyNorm = meteor.vy / Math.hypot(meteor.vx, meteor.vy);
      const tailX = headX - vxNorm * meteor.length;
      const tailY = headY - vyNorm * meteor.length;
      const fade = Math.sin(Math.PI * Math.min(1, progress * 1.1));
      const gradient = ctx.createLinearGradient(headX, headY, tailX, tailY);
      gradient.addColorStop(0, `rgba(224,246,255,${0.75 * fade})`);
      gradient.addColorStop(0.35, `rgba(125,225,252,${0.32 * fade})`);
      gradient.addColorStop(1, 'rgba(125,225,252,0)');
      ctx.globalAlpha = 1;
      ctx.strokeStyle = gradient;
      ctx.lineWidth = 1.6;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(headX, headY);
      ctx.lineTo(tailX, tailY);
      ctx.stroke();
      ctx.fillStyle = `rgba(240,251,255,${0.9 * fade})`;
      ctx.beginPath();
      ctx.arc(headX, headY, 1.4, 0, Math.PI * 2);
      ctx.fill();
    }

    function drawFrame(now: number) {
      const dt = Math.min(0.05, Math.max(0, (now - lastFrameAt) / 1000));
      lastFrameAt = now;
      parallaxX += (parallaxTargetX - parallaxX) * 0.04;
      parallaxY += (parallaxTargetY - parallaxY) * 0.04;
      ctx.clearRect(0, 0, width, height);
      const t = now / 1000;
      for (const s of stars) {
        s.x += s.driftX * dt * (0.3 + s.depth);
        s.y += s.driftY * dt * (0.3 + s.depth);
        const margin = 3;
        if (s.x < -margin) s.x = width + margin;
        else if (s.x > width + margin) s.x = -margin;
        if (s.y < -margin) s.y = height + margin;
        else if (s.y > height + margin) s.y = -margin;
        const twinkle = 0.72 + 0.28 * Math.sin(t * s.twinkleSpeed * Math.PI + s.twinklePhase);
        const px = s.x + parallaxX * (2 + s.depth * 7);
        const py = s.y + parallaxY * (2 + s.depth * 7);
        ctx.globalAlpha = Math.max(0.05, Math.min(1, s.baseAlpha * twinkle));
        ctx.fillStyle = `rgb(${s.color})`;
        ctx.beginPath();
        ctx.arc(px, py, s.radius, 0, Math.PI * 2);
        ctx.fill();
        // Very few bright near stars get a faint halo; no shadowBlur (costly).
        if (s.depth > 0.9) {
          ctx.globalAlpha *= 0.25;
          ctx.beginPath();
          ctx.arc(px, py, s.radius * 2.6, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.globalAlpha = 1;
      if (!meteor.active && now >= meteor.nextSpawnAt) spawnMeteor(now);
      drawMeteor(now);
    }

    function loop(now: number) {
      if (!running) return;
      rafId = window.requestAnimationFrame(loop);
      if (now - lastDrawAt < 33) return; // ~30 fps is ample for this effect
      lastDrawAt = now;
      drawFrame(now);
    }

    function start() {
      if (running || reducedMotion.matches) return;
      running = true;
      lastFrameAt = performance.now();
      lastDrawAt = 0;
      rafId = window.requestAnimationFrame(loop);
    }

    function stop() {
      running = false;
      if (rafId) window.cancelAnimationFrame(rafId);
      rafId = 0;
    }

    function maybeRun() {
      if (!document.hidden && inViewport && !reducedMotion.matches) start();
      else stop();
    }

    function onVisibilityChange() {
      maybeRun();
    }

    function onPointerMove(event: PointerEvent) {
      if (!finePointer.matches || reducedMotion.matches) return;
      parallaxTargetX = event.clientX / window.innerWidth - 0.5;
      parallaxTargetY = event.clientY / window.innerHeight - 0.5;
    }

    let resizeTimer = 0;
    const observer = new ResizeObserver(() => {
      if (resizeTimer) window.clearTimeout(resizeTimer);
      resizeTimer = window.setTimeout(() => resize(), 120);
    });
    observer.observe(container);

    const intersection = new IntersectionObserver(
      (entries) => {
        inViewport = entries[0]?.isIntersecting ?? true;
        maybeRun();
      },
      { threshold: 0 },
    );
    intersection.observe(container);

    document.addEventListener('visibilitychange', onVisibilityChange);
    window.addEventListener('pointermove', onPointerMove, { passive: true });
    reducedMotion.addEventListener?.('change', () => {
      if (reducedMotion.matches) {
        stop();
        drawStatic();
      } else {
        maybeRun();
      }
    });

    resize();
    maybeRun();

    return () => {
      stop();
      observer.disconnect();
      intersection.disconnect();
      if (resizeTimer) window.clearTimeout(resizeTimer);
      document.removeEventListener('visibilitychange', onVisibilityChange);
      window.removeEventListener('pointermove', onPointerMove);
    };
  }, []);

  return (
    <div
      ref={containerRef}
      aria-hidden="true"
      className="pointer-events-none absolute inset-0 overflow-hidden"
    >
      {/* Deep-space base + restrained nebula gradients (also the no-canvas fallback) */}
      <div
        className="absolute inset-0"
        style={{
          background:
            'radial-gradient(ellipse 90% 55% at 72% -10%, rgba(56,130,246,0.13), transparent 60%),' +
            'radial-gradient(ellipse 70% 50% at 12% 28%, rgba(124,58,237,0.09), transparent 65%),' +
            'radial-gradient(ellipse 60% 45% at 85% 72%, rgba(8,145,178,0.08), transparent 65%),' +
            'linear-gradient(to bottom, rgba(7,12,24,0.45), rgba(3,7,18,0.18) 45%, rgba(3,7,18,0.45))',
        }}
      />
      <canvas
        ref={canvasRef}
        className="absolute inset-0 h-full w-full"
        style={{ display: 'block' }}
      />
      {/* Soft vignette keeps edges calm and content readable */}
      <div
        className="absolute inset-0"
        style={{
          background:
            'radial-gradient(ellipse 120% 90% at 50% 40%, transparent 55%, rgba(2,4,10,0.38) 100%)',
        }}
      />
    </div>
  );
};

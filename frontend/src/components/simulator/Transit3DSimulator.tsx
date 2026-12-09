import React, { useEffect, useRef, useState, useCallback } from 'react';
import * as THREE from 'three';
import { Play, Pause, RotateCcw, Eye, Compass, ChevronRight, ChevronLeft, Sparkles, CheckCircle2 } from 'lucide-react';
import { SimulatorPreset, GUIDED_TRANSIT_STEPS, GuidedTourStep } from '../../data/astroData';

interface Props {
  preset: SimulatorPreset;
  onSelectStep?: (step: GuidedTourStep) => void;
}

export const Transit3DSimulator: React.FC<Props> = ({ preset }) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const animFrameRef = useRef<number | null>(null);

  // Simulation controls state
  const [isPlaying, setIsPlaying] = useState<boolean>(true);
  const [inclinationDeg, setInclinationDeg] = useState<number>(preset.inclinationDeg);
  const [radiusRatio, setRadiusRatio] = useState<number>(preset.radiusRatio);
  const [semiMajorAxis, setSemiMajorAxis] = useState<number>(preset.semiMajorAxis || 14.0);
  const [orbitalSpeed, setOrbitalSpeed] = useState<number>(1.0);
  const [showOrbitalPlane, setShowOrbitalPlane] = useState<boolean>(true);
  const [showSightline, setShowSightline] = useState<boolean>(true);
  const [showTransitChord, setShowTransitChord] = useState<boolean>(true);
  const [cameraPreset, setCameraPreset] = useState<'observer' | 'perspective' | 'topDown'>('perspective');

  // Guided Explanation state
  const [isGuidedMode, setIsGuidedMode] = useState<boolean>(false);
  const [currentStepIdx, setCurrentStepIdx] = useState<number>(0);
  const [guidedPlaying, setGuidedPlaying] = useState<boolean>(false);

  // Real-time telemetry exposed to UI
  const [telemetry, setTelemetry] = useState<{
    trueAnomalyDeg: number;
    inTransit: boolean;
    transitStage: 'baseline' | 'ingress' | 'mid_transit' | 'egress';
    currentFlux: number;
    impactParameter: number;
    stageExplanation: string;
  }>({
    trueAnomalyDeg: 0,
    inTransit: false,
    transitStage: 'baseline',
    currentFlux: 1.0,
    impactParameter: 0,
    stageExplanation: 'Out-of-transit baseline: Full starlight reaches the Kepler space telescope.',
  });

  // Screen-projected 2D coordinates for anchored labels
  const [projectedLabels, setProjectedLabels] = useState<{
    star: { x: number; y: number; visible: boolean };
    planet: { x: number; y: number; visible: boolean };
    earth: { x: number; y: number; visible: boolean };
  }>({
    star: { x: 0, y: 0, visible: false },
    planet: { x: 0, y: 0, visible: false },
    earth: { x: 0, y: 0, visible: false },
  });

  // Scene references for updates
  const sceneRef = useRef<{
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    renderer: THREE.WebGLRenderer;
    starMesh: THREE.Mesh;
    planetMesh: THREE.Mesh;
    orbitLine: THREE.Line;
    planeMesh: THREE.Mesh;
    sightlineArrow: THREE.ArrowHelper;
    transitChordLine: THREE.Line;
    earthGroup: THREE.Group;
    directionArrows: THREE.Group;
    currentAngle: number;
    targetAngle: number | null;
    isUserInteracting: boolean;
    lastMouseX: number;
    lastMouseY: number;
    spherical: { radius: number; theta: number; phi: number };
  } | null>(null);

  const starRadius = 2.4; // 3D units

  // Update local state when preset changes
  useEffect(() => {
    setInclinationDeg(preset.inclinationDeg);
    setRadiusRatio(preset.radiusRatio);
    setSemiMajorAxis(preset.semiMajorAxis || 14.0);
    if (sceneRef.current) {
      sceneRef.current.currentAngle = 0;
      sceneRef.current.targetAngle = null;
    }
  }, [preset]);

  // Compute impact parameter b = (a / R*) * cos(i)
  const impactParameter = (semiMajorAxis / starRadius) * Math.cos((inclinationDeg * Math.PI) / 180);

  // Initialize Three.js scene
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const width = canvas.clientWidth || 800;
    const height = canvas.clientHeight || 480;

    // 1. Scene & Camera
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x030712);

    const camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 1000);
    camera.position.set(0, 8, 30);
    camera.lookAt(0, 0, 0);

    // 2. Renderer
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.3;

    // 3. Background Starfield
    const starsGeo = new THREE.BufferGeometry();
    const starCount = 900;
    const starPositions = new Float32Array(starCount * 3);
    for (let i = 0; i < starCount * 3; i += 3) {
      const r = 110 + Math.random() * 80;
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      starPositions[i] = r * Math.sin(phi) * Math.cos(theta);
      starPositions[i + 1] = r * Math.sin(phi) * Math.sin(theta);
      starPositions[i + 2] = r * Math.cos(phi);
    }
    starsGeo.setAttribute('position', new THREE.BufferAttribute(starPositions, 3));
    const starsMat = new THREE.PointsMaterial({ color: 0x94A3B8, size: 0.85, transparent: true, opacity: 0.65 });
    const starField = new THREE.Points(starsGeo, starsMat);
    scene.add(starField);

    // 4. Central Host Star
    const starGeo = new THREE.SphereGeometry(starRadius, 48, 48);
    const starMat = new THREE.MeshBasicMaterial({
      color: preset.starColorHex || 0xFFE082,
    });
    const starMesh = new THREE.Mesh(starGeo, starMat);
    scene.add(starMesh);

    // Star Corona
    const coronaGeo = new THREE.SphereGeometry(starRadius * 1.18, 32, 32);
    const coronaMat = new THREE.MeshBasicMaterial({
      color: preset.starCoronaHex || 0xFFA000,
      transparent: true,
      opacity: 0.28,
      side: THREE.BackSide,
    });
    const coronaMesh = new THREE.Mesh(coronaGeo, coronaMat);
    starMesh.add(coronaMesh);

    // Point Light from star
    const starLight = new THREE.PointLight(0xFFFFFF, 3.8, 100);
    scene.add(starLight);

    const ambientLight = new THREE.AmbientLight(0x1E293B, 0.45);
    scene.add(ambientLight);

    // 5. Orbiting Exoplanet (Scale visually so beginner can see it clearly!)
    const visualPlanetRadius = Math.max(0.40, starRadius * radiusRatio * 1.4);
    const planetGeo = new THREE.SphereGeometry(visualPlanetRadius, 32, 32);
    const planetMat = new THREE.MeshStandardMaterial({
      color: preset.planetColorHex || 0x0EA5E9,
      roughness: 0.6,
      metalness: 0.1,
    });
    const planetMesh = new THREE.Mesh(planetGeo, planetMat);
    scene.add(planetMesh);

    // Planet Atmospheric Rim / Glow
    const atmGeo = new THREE.SphereGeometry(visualPlanetRadius * 1.08, 16, 16);
    const atmMat = new THREE.MeshBasicMaterial({
      color: 0x38BDF8,
      transparent: true,
      opacity: 0.25,
      side: THREE.BackSide,
    });
    const atmMesh = new THREE.Mesh(atmGeo, atmMat);
    planetMesh.add(atmMesh);

    // 6. Orbital Trajectory Line
    const orbitPoints: THREE.Vector3[] = [];
    const orbitSegments = 128;
    for (let i = 0; i <= orbitSegments; i++) {
      const angle = (i / orbitSegments) * Math.PI * 2;
      orbitPoints.push(new THREE.Vector3(Math.cos(angle) * semiMajorAxis, 0, Math.sin(angle) * semiMajorAxis));
    }
    const orbitGeo = new THREE.BufferGeometry().setFromPoints(orbitPoints);
    const orbitMat = new THREE.LineBasicMaterial({ color: 0x0284C7, transparent: true, opacity: 0.65 });
    const orbitLine = new THREE.Line(orbitGeo, orbitMat);
    scene.add(orbitLine);

    // Directional Arrow Markers along Orbit (indicating counter-clockwise prograde motion)
    const directionArrows = new THREE.Group();
    [0.25, 0.75, 1.25, 1.75].forEach((mult) => {
      const a = mult * Math.PI;
      const x = Math.cos(a) * semiMajorAxis;
      const z = Math.sin(a) * semiMajorAxis;
      const dirX = -Math.sin(a);
      const dirZ = Math.cos(a);
      const arrowDir = new THREE.Vector3(dirX, 0, dirZ).normalize();
      const arrowOrigin = new THREE.Vector3(x, 0, z);
      const arrow = new THREE.ArrowHelper(arrowDir, arrowOrigin, 1.4, 0x38BDF8, 0.6, 0.4);
      directionArrows.add(arrow);
    });
    scene.add(directionArrows);

    // 7. Orbital Plane Disc
    const planeGeo = new THREE.RingGeometry(2.6, semiMajorAxis * 1.15, 64);
    const planeMat = new THREE.MeshBasicMaterial({
      color: 0x0369A1,
      transparent: true,
      opacity: 0.08,
      side: THREE.DoubleSide,
    });
    const planeMesh = new THREE.Mesh(planeGeo, planeMat);
    planeMesh.rotation.x = Math.PI / 2;
    scene.add(planeMesh);

    // 8. Transit Chord across Host Star Disk (Projected transit path)
    const chordPoints = [
      new THREE.Vector3(-starRadius * 0.98, -starRadius * Math.cos((inclinationDeg * Math.PI) / 180), starRadius * 0.99),
      new THREE.Vector3(starRadius * 0.98, -starRadius * Math.cos((inclinationDeg * Math.PI) / 180), starRadius * 0.99),
    ];
    const chordGeo = new THREE.BufferGeometry().setFromPoints(chordPoints);
    const chordMat = new THREE.LineDashedMaterial({
      color: 0x06B6D4,
      dashSize: 0.25,
      gapSize: 0.15,
      linewidth: 2,
    });
    const transitChordLine = new THREE.Line(chordGeo, chordMat);
    transitChordLine.computeLineDistances();
    scene.add(transitChordLine);

    // 9. Observer / Earth & Kepler Space Telescope Group (positioned along +Z sightline)
    const earthGroup = new THREE.Group();
    earthGroup.position.set(0, 0, semiMajorAxis * 1.45);

    // Earth blue sphere
    const earthGeo = new THREE.SphereGeometry(1.2, 24, 24);
    const earthMat = new THREE.MeshStandardMaterial({
      color: 0x2563EB,
      roughness: 0.5,
      metalness: 0.1,
    });
    const earthMesh = new THREE.Mesh(earthGeo, earthMat);
    earthGroup.add(earthMesh);

    // Kepler Telescope silhouette ring
    const keplerRingsGeo = new THREE.TorusGeometry(1.6, 0.08, 16, 32);
    const keplerRingsMat = new THREE.MeshBasicMaterial({ color: 0x38BDF8, transparent: true, opacity: 0.7 });
    const keplerRings = new THREE.Mesh(keplerRingsGeo, keplerRingsMat);
    earthGroup.add(keplerRings);

    scene.add(earthGroup);

    // 10. Observer Line of Sight Vector (pointing towards Earth along +Z axis)
    const dir = new THREE.Vector3(0, 0, 1);
    const origin = new THREE.Vector3(0, 0, 0);
    const sightlineArrow = new THREE.ArrowHelper(dir, origin, semiMajorAxis * 1.4, 0x38BDF8, 1.2, 0.5);
    scene.add(sightlineArrow);

    // Interaction spherical state (distance, polar phi, azimuth theta)
    const spherical = {
      radius: 32,
      theta: 0.30, // azimuth
      phi: 1.25,   // polar (from +Y down)
    };

    sceneRef.current = {
      scene,
      camera,
      renderer,
      starMesh,
      planetMesh,
      orbitLine,
      planeMesh,
      sightlineArrow,
      transitChordLine,
      earthGroup,
      directionArrows,
      currentAngle: 0,
      targetAngle: null,
      isUserInteracting: false,
      lastMouseX: 0,
      lastMouseY: 0,
      spherical,
    };

    // Resize handler
    const handleResize = () => {
      if (!canvas || !sceneRef.current) return;
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      sceneRef.current.camera.aspect = w / h;
      sceneRef.current.camera.updateProjectionMatrix();
      sceneRef.current.renderer.setSize(w, h);
    };
    window.addEventListener('resize', handleResize);

    return () => {
      window.removeEventListener('resize', handleResize);
      if (animFrameRef.current) cancelAnimationFrame(animFrameRef.current);
      renderer.dispose();
      starGeo.dispose();
      starMat.dispose();
      planetGeo.dispose();
      planetMat.dispose();
      starsGeo.dispose();
      starsMat.dispose();
    };
  }, []);

  // Update Geometry and Materials when parameters change
  useEffect(() => {
    if (!sceneRef.current) return;
    const { orbitLine, planeMesh, planetMesh, starMesh, transitChordLine, directionArrows, earthGroup } = sceneRef.current;

    // 1. Update star color
    (starMesh.material as THREE.MeshBasicMaterial).color.setHex(preset.starColorHex || 0xFFE082);

    // 2. Update planet size
    const visualPlanetRadius = Math.max(0.40, starRadius * radiusRatio * 1.4);
    planetMesh.geometry.dispose();
    planetMesh.geometry = new THREE.SphereGeometry(visualPlanetRadius, 32, 32);
    (planetMesh.material as THREE.MeshStandardMaterial).color.setHex(preset.planetColorHex || 0x0EA5E9);

    // 3. Update orbit trajectory curve
    const orbitPoints: THREE.Vector3[] = [];
    const orbitSegments = 128;
    for (let i = 0; i <= orbitSegments; i++) {
      const angle = (i / orbitSegments) * Math.PI * 2;
      orbitPoints.push(new THREE.Vector3(Math.cos(angle) * semiMajorAxis, 0, Math.sin(angle) * semiMajorAxis));
    }
    orbitLine.geometry.dispose();
    orbitLine.geometry = new THREE.BufferGeometry().setFromPoints(orbitPoints);

    // 4. Update inclination rotation (tilt around X axis)
    const incRad = ((90 - inclinationDeg) * Math.PI) / 180;
    orbitLine.rotation.x = incRad;
    planeMesh.rotation.x = Math.PI / 2 + incRad;
    directionArrows.rotation.x = incRad;

    // 5. Update Transit Chord Line on stellar front disk
    const yChord = -semiMajorAxis * Math.sin(incRad);
    const chordPoints = [
      new THREE.Vector3(-starRadius * 0.95, yChord, starRadius * 0.98),
      new THREE.Vector3(starRadius * 0.95, yChord, starRadius * 0.98),
    ];
    transitChordLine.geometry.dispose();
    transitChordLine.geometry = new THREE.BufferGeometry().setFromPoints(chordPoints);
    transitChordLine.computeLineDistances();

    // 6. Update Earth group distance
    earthGroup.position.set(0, 0, semiMajorAxis * 1.45);

    // Visibility toggles
    planeMesh.visible = showOrbitalPlane;
    sceneRef.current.sightlineArrow.visible = showSightline;
    transitChordLine.visible = showTransitChord;
  }, [preset, radiusRatio, semiMajorAxis, inclinationDeg, showOrbitalPlane, showSightline, showTransitChord]);

  // Set Camera Presets
  const applyCameraPreset = useCallback((presetType: 'observer' | 'perspective' | 'topDown') => {
    if (!sceneRef.current) return;
    setCameraPreset(presetType);
    const { spherical } = sceneRef.current;

    if (presetType === 'observer') {
      spherical.radius = 29;
      spherical.phi = Math.PI / 2;
      spherical.theta = 0;
    } else if (presetType === 'topDown') {
      spherical.radius = 35;
      spherical.phi = 0.05;
      spherical.theta = 0;
    } else {
      spherical.radius = 32;
      spherical.phi = 1.25;
      spherical.theta = 0.35;
    }
  }, []);

  // Guided Step Jump
  const handleSelectGuidedStep = (stepIdx: number) => {
    setCurrentStepIdx(stepIdx);
    const targetDeg = GUIDED_TRANSIT_STEPS[stepIdx].orbitalAngleDeg;
    if (sceneRef.current) {
      sceneRef.current.targetAngle = (targetDeg * Math.PI) / 180;
    }
  };

  // Guided Tour Auto-play Loop
  useEffect(() => {
    if (!isGuidedMode || !guidedPlaying) return;

    const timer = setInterval(() => {
      setCurrentStepIdx((prev) => {
        const next = (prev + 1) % GUIDED_TRANSIT_STEPS.length;
        handleSelectGuidedStep(next);
        return next;
      });
    }, 4500);

    return () => clearInterval(timer);
  }, [isGuidedMode, guidedPlaying]);

  // Animation Loop
  useEffect(() => {
    let lastTime = performance.now();

    const animate = (currentTime: number) => {
      const delta = (currentTime - lastTime) / 1000;
      lastTime = currentTime;

      if (sceneRef.current) {
        const { camera, renderer, scene, planetMesh, spherical, starMesh, earthGroup } = sceneRef.current;

        // Smooth angle update
        if (sceneRef.current.targetAngle !== null) {
          const diff = sceneRef.current.targetAngle - sceneRef.current.currentAngle;
          if (Math.abs(diff) < 0.02) {
            sceneRef.current.currentAngle = sceneRef.current.targetAngle;
            sceneRef.current.targetAngle = null;
          } else {
            sceneRef.current.currentAngle += diff * delta * 4.0;
          }
        } else if (isPlaying && !isGuidedMode) {
          const dAngle = (delta * (2.0 * Math.PI) * orbitalSpeed) / 5.0;
          sceneRef.current.currentAngle = (sceneRef.current.currentAngle + dAngle) % (2.0 * Math.PI);
        }

        const angle = sceneRef.current.currentAngle;
        const incRad = ((90 - inclinationDeg) * Math.PI) / 180;

        // Planet Cartesian coordinates in inclined orbital frame
        const xOrb = Math.sin(angle) * semiMajorAxis;
        const zOrb = Math.cos(angle) * semiMajorAxis;

        const x = xOrb;
        const y = -zOrb * Math.sin(incRad);
        const z = zOrb * Math.cos(incRad);

        planetMesh.position.set(x, y, z);

        // Update Camera Position from Spherical coordinates
        camera.position.x = spherical.radius * Math.sin(spherical.phi) * Math.sin(spherical.theta);
        camera.position.y = spherical.radius * Math.cos(spherical.phi);
        camera.position.z = spherical.radius * Math.sin(spherical.phi) * Math.cos(spherical.theta);
        camera.lookAt(0, 0, 0);

        // Transit Detection Telemetry
        const pRadius = starRadius * radiusRatio;
        const projectedDist = Math.sqrt(x * x + y * y);
        const inTransit = z > 0 && projectedDist < (starRadius + pRadius);

        // Transit Phase Identification
        let stage: 'baseline' | 'ingress' | 'mid_transit' | 'egress' = 'baseline';
        let explanation = 'Out-of-transit baseline: Full starlight reaches the Kepler space telescope.';
        let flux = 1.0;

        if (inTransit) {
          const maxDepth = Math.pow(radiusRatio, 2);
          if (projectedDist <= starRadius - pRadius) {
            stage = 'mid_transit';
            const mu = Math.sqrt(Math.max(0, 1.0 - Math.pow(projectedDist / starRadius, 2)));
            const limbFactor = 1.0 - 0.4 * (1.0 - mu);
            flux = 1.0 - maxDepth * limbFactor;
            explanation = 'Mid-transit: Planet fully projected against host star; maximum occultation depth.';
          } else {
            const overlapFrac = (starRadius + pRadius - projectedDist) / (2 * pRadius);
            flux = 1.0 - maxDepth * Math.max(0, Math.min(1, overlapFrac));
            if (Math.cos(angle) > 0) {
              stage = 'ingress';
              explanation = 'Ingress: Planet leading limb begins crossing the host star disk; flux drops.';
            } else {
              stage = 'egress';
              explanation = 'Egress: Planet trailing limb departs the stellar disk; flux restores to baseline.';
            }
          }
        }

        setTelemetry({
          trueAnomalyDeg: (angle * 180) / Math.PI,
          inTransit,
          transitStage: stage,
          currentFlux: flux,
          impactParameter,
          stageExplanation: explanation,
        });

        // 2D Screen Projection for Spatial Coherence Labels
        if (canvasRef.current) {
          const canvasW = canvasRef.current.clientWidth;
          const canvasH = canvasRef.current.clientHeight;

          const toScreen = (pos: THREE.Vector3) => {
            const v = pos.clone().project(camera);
            const isFront = v.z < 1.0;
            return {
              x: (v.x * 0.5 + 0.5) * canvasW,
              y: (-v.y * 0.5 + 0.5) * canvasH,
              visible: isFront,
            };
          };

          setProjectedLabels({
            star: toScreen(starMesh.position),
            planet: toScreen(planetMesh.position),
            earth: toScreen(earthGroup.position),
          });
        }

        renderer.render(scene, camera);
      }

      animFrameRef.current = requestAnimationFrame(animate);
    };

    animFrameRef.current = requestAnimationFrame(animate);

    return () => {
      if (animFrameRef.current) cancelAnimationFrame(animFrameRef.current);
    };
  }, [isPlaying, isGuidedMode, inclinationDeg, radiusRatio, semiMajorAxis, orbitalSpeed, impactParameter]);

  // Mouse Orbit Controls
  const handleMouseDown = (e: React.MouseEvent) => {
    if (!sceneRef.current) return;
    sceneRef.current.isUserInteracting = true;
    sceneRef.current.lastMouseX = e.clientX;
    sceneRef.current.lastMouseY = e.clientY;
  };

  const handleMouseMove = (e: React.MouseEvent) => {
    if (!sceneRef.current || !sceneRef.current.isUserInteracting) return;
    const dx = e.clientX - sceneRef.current.lastMouseX;
    const dy = e.clientY - sceneRef.current.lastMouseY;
    sceneRef.current.lastMouseX = e.clientX;
    sceneRef.current.lastMouseY = e.clientY;

    const { spherical } = sceneRef.current;
    spherical.theta -= dx * 0.008;
    spherical.phi = Math.max(0.05, Math.min(Math.PI - 0.05, spherical.phi - dy * 0.008));
  };

  const handleMouseUp = () => {
    if (sceneRef.current) sceneRef.current.isUserInteracting = false;
  };

  const handleWheel = (e: React.WheelEvent) => {
    if (!sceneRef.current) return;
    e.preventDefault();
    const { spherical } = sceneRef.current;
    spherical.radius = Math.max(12, Math.min(65, spherical.radius + e.deltaY * 0.03));
  };

  // Generate 2D synchronized transit light curve array (centered on mid-transit at theta = 0)
  const curvePoints = Array.from({ length: 140 }, (_, i) => {
    const a = -Math.PI + (i / 139) * 2 * Math.PI;
    const xOrb = Math.sin(a) * semiMajorAxis;
    const zOrb = Math.cos(a) * semiMajorAxis;
    const incRad = ((90 - inclinationDeg) * Math.PI) / 180;
    const x = xOrb;
    const y = -zOrb * Math.sin(incRad);
    const z = zOrb * Math.cos(incRad);
    const pRadius = starRadius * radiusRatio;
    const dist = Math.sqrt(x * x + y * y);
    let f = 1.0;
    if (z > 0 && dist < starRadius + pRadius) {
      const depth = Math.pow(radiusRatio, 2);
      if (dist <= starRadius - pRadius) {
        const mu = Math.sqrt(Math.max(0, 1.0 - Math.pow(dist / starRadius, 2)));
        f = 1.0 - depth * (1.0 - 0.4 * (1.0 - mu));
      } else {
        const overlap = (starRadius + pRadius - dist) / (2 * pRadius);
        f = 1.0 - depth * Math.max(0, Math.min(1, overlap));
      }
    }
    return { angleRad: a, flux: f };
  });

  return (
    <div className="space-y-6">
      {/* 1. Mandatory Explicit Star-Planet Relationship & System Identity Panel */}
      <div className="bg-space-900 border-2 border-cyan-800/80 rounded-2xl p-6 shadow-2xl relative overflow-hidden backdrop-blur-md">
        <div className="flex flex-wrap items-center justify-between gap-4 mb-4 pb-4 border-b border-slate-800">
          <div>
            <div className="text-[10px] font-mono tracking-widest text-cyan-400 font-bold uppercase mb-1 flex items-center gap-2">
              <span className="w-2 h-2 rounded-full bg-cyan-400 animate-pulse"></span>
              SYSTEM IDENTITY SPECIFICATION
            </div>
            <h2 className="text-xl font-extrabold text-white tracking-tight flex items-center gap-2">
              {preset.hostStar} &bull; {preset.orbitingPlanet}
            </h2>
          </div>

          {/* Mandatory Prominent Distinction Label */}
          <div className="px-3.5 py-1.5 rounded-xl bg-amber-950/80 border border-amber-600/80 text-amber-300 font-mono text-xs font-bold tracking-wide shadow-glow-amber">
            {preset.discoveryLabel}
          </div>
        </div>

        {/* 4 Required System Fields */}
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 font-mono text-xs">
          <div className="bg-space-950 p-3.5 rounded-xl border border-slate-800">
            <span className="text-slate-400 text-[10px] uppercase font-bold tracking-wider">HOST STAR</span>
            <div className="text-sm font-bold text-amber-300 mt-1">{preset.hostStar}</div>
            <div className="text-[11px] text-slate-400 mt-0.5">{preset.hostStarDetails}</div>
          </div>

          <div className="bg-space-950 p-3.5 rounded-xl border border-slate-800">
            <span className="text-slate-400 text-[10px] uppercase font-bold tracking-wider">ORBITING PLANET</span>
            <div className="text-sm font-bold text-cyan-300 mt-1">{preset.orbitingPlanet}</div>
            <div className="text-[11px] text-slate-400 mt-0.5">{preset.planetDetails}</div>
          </div>

          <div className="bg-space-950 p-3.5 rounded-xl border border-slate-800">
            <span className="text-slate-400 text-[10px] uppercase font-bold tracking-wider">SYSTEM TYPE</span>
            <div className="text-sm font-bold text-slate-200 mt-1">{preset.systemType}</div>
            <div className="text-[11px] text-slate-400 mt-0.5">Known benchmark system for educational clarity</div>
          </div>

          <div className="bg-space-950 p-3.5 rounded-xl border border-slate-800">
            <span className="text-slate-400 text-[10px] uppercase font-bold tracking-wider">DATA SOURCE</span>
            <div className="text-sm font-bold text-slate-200 mt-1">Preset simulation parameters</div>
            <div className="text-[11px] text-slate-400 mt-0.5">{preset.dataSource}</div>
          </div>
        </div>
      </div>

      {/* 2. Mode Selector: Free Orbit vs Guided 5-Step Explanation */}
      <div className="flex flex-wrap items-center justify-between gap-4 bg-space-900 border border-slate-800 p-4 rounded-2xl shadow-lg">
        <div className="flex items-center gap-2">
          <button
            onClick={() => {
              setIsGuidedMode(false);
              setGuidedPlaying(false);
            }}
            className={`px-4 py-2 rounded-xl text-xs font-mono font-bold transition-all ${
              !isGuidedMode
                ? 'bg-cyan-600 text-white shadow-glow-cyan'
                : 'bg-space-950 text-slate-400 hover:text-white border border-slate-800'
            }`}
          >
            Free Orbit Exploration
          </button>
          <button
            onClick={() => {
              setIsGuidedMode(true);
              handleSelectGuidedStep(0);
            }}
            className={`px-4 py-2 rounded-xl text-xs font-mono font-bold flex items-center gap-2 transition-all ${
              isGuidedMode
                ? 'bg-gradient-to-r from-cyan-600 to-blue-600 text-white shadow-glow-cyan'
                : 'bg-space-950 text-cyan-400 hover:text-cyan-300 border border-cyan-800/60'
            }`}
          >
            <Sparkles className="w-4 h-4 text-amber-300 animate-spin" /> Play Transit Explanation (5 Steps)
          </button>
        </div>

        {/* Camera Preset Buttons */}
        <div className="flex items-center gap-1.5 bg-space-950 p-1 rounded-xl border border-slate-800 font-mono text-xs">
          <button
            onClick={() => applyCameraPreset('observer')}
            className={`px-3 py-1.5 rounded-lg transition-colors flex items-center gap-1.5 ${
              cameraPreset === 'observer' ? 'bg-cyan-500 text-space-950 font-bold' : 'text-slate-300 hover:bg-space-800'
            }`}
          >
            <Eye className="w-3.5 h-3.5" /> Observer View (Kepler)
          </button>
          <button
            onClick={() => applyCameraPreset('perspective')}
            className={`px-3 py-1.5 rounded-lg transition-colors flex items-center gap-1.5 ${
              cameraPreset === 'perspective' ? 'bg-cyan-500 text-space-950 font-bold' : 'text-slate-300 hover:bg-space-800'
            }`}
          >
            <Compass className="w-3.5 h-3.5" /> 3D Perspective
          </button>
          <button
            onClick={() => applyCameraPreset('topDown')}
            className={`px-3 py-1.5 rounded-lg transition-colors flex items-center gap-1.5 ${
              cameraPreset === 'topDown' ? 'bg-cyan-500 text-space-950 font-bold' : 'text-slate-300 hover:bg-space-800'
            }`}
          >
            Top-Down Plane
          </button>
        </div>
      </div>

      {/* Guided 5-Step Tour Control Bar (Visible when Guided Mode is Active) */}
      {isGuidedMode && (
        <div className="bg-space-900 border-2 border-cyan-500/50 rounded-2xl p-5 shadow-2xl space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-2">
              <span className="w-7 h-7 rounded-full bg-cyan-500 text-space-950 font-extrabold flex items-center justify-center text-xs font-mono">
                {currentStepIdx + 1}
              </span>
              <div>
                <div className="text-xs font-mono text-cyan-400 font-bold">
                  STEP {currentStepIdx + 1} OF 5 &bull; {GUIDED_TRANSIT_STEPS[currentStepIdx].title}
                </div>
                <div className="text-sm font-bold text-white">
                  {GUIDED_TRANSIT_STEPS[currentStepIdx].explanation}
                </div>
              </div>
            </div>

            {/* Play/Pause & Step Navigation */}
            <div className="flex items-center gap-2 font-mono text-xs">
              <button
                onClick={() => setGuidedPlaying(!guidedPlaying)}
                className="px-3.5 py-1.5 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white font-bold flex items-center gap-1.5 shadow-glow-cyan"
              >
                {guidedPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                {guidedPlaying ? 'Pause Tour' : 'Auto Play'}
              </button>
              <button
                onClick={() => handleSelectGuidedStep((currentStepIdx - 1 + 5) % 5)}
                className="p-1.5 rounded-xl bg-space-800 hover:bg-space-700 text-slate-300 border border-slate-700"
                title="Previous Step"
              >
                <ChevronLeft className="w-4 h-4" />
              </button>
              <button
                onClick={() => handleSelectGuidedStep((currentStepIdx + 1) % 5)}
                className="p-1.5 rounded-xl bg-space-800 hover:bg-space-700 text-slate-300 border border-slate-700"
                title="Next Step"
              >
                <ChevronRight className="w-4 h-4" />
              </button>
            </div>
          </div>

          {/* 5-Step Progress Tabs */}
          <div className="grid grid-cols-5 gap-2 pt-2 border-t border-slate-800/80 font-mono text-xs">
            {GUIDED_TRANSIT_STEPS.map((s, idx) => (
              <button
                key={s.step}
                onClick={() => handleSelectGuidedStep(idx)}
                className={`p-2.5 rounded-xl text-left border transition-all ${
                  currentStepIdx === idx
                    ? 'bg-cyan-950/90 border-cyan-500 text-cyan-300 shadow-glow-cyan'
                    : 'bg-space-950 border-slate-800 text-slate-400 hover:text-slate-200'
                }`}
              >
                <div className="font-bold flex items-center justify-between">
                  <span>Step {s.step}</span>
                  {currentStepIdx === idx && <CheckCircle2 className="w-3.5 h-3.5 text-cyan-400" />}
                </div>
                <div className="text-[10px] truncate mt-0.5">{s.title}</div>
              </button>
            ))}
          </div>

          {/* Corresponding Light Curve Explanation */}
          <div className="p-3 bg-space-950 rounded-xl border border-slate-800 text-xs font-mono flex items-start gap-3">
            <span className="px-2 py-0.5 rounded bg-cyan-950 text-cyan-400 border border-cyan-800 text-[10px] font-bold shrink-0">
              LIGHT CURVE CHANGE
            </span>
            <div className="text-slate-300">
              {GUIDED_TRANSIT_STEPS[currentStepIdx].lightCurveImpact}{' '}
              <span className="text-slate-400">({GUIDED_TRANSIT_STEPS[currentStepIdx].scientificInsight})</span>
            </div>
          </div>
        </div>
      )}

      {/* 3. Main 3D Canvas Area with Spatially Coherent Floating Labels & Legend */}
      <div className="relative w-full h-[500px] bg-space-950 rounded-2xl overflow-hidden border border-slate-800 shadow-2xl cursor-grab active:cursor-grabbing">
        <canvas
          ref={canvasRef}
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={handleMouseUp}
          onMouseLeave={handleMouseUp}
          onWheel={handleWheel}
          className="w-full h-full block"
        />

        {/* Spatially Coherent Projected 2D Anchor Badges */}
        {projectedLabels.star.visible && (
          <div
            style={{
              position: 'absolute',
              left: `${projectedLabels.star.x}px`,
              top: `${projectedLabels.star.y - 40}px`,
              transform: 'translate(-50%, -100%)',
            }}
            className="pointer-events-none px-2.5 py-1 rounded-lg bg-amber-950/90 border border-amber-600/80 text-amber-300 text-[11px] font-mono font-bold shadow-lg backdrop-blur-sm whitespace-nowrap"
          >
            ★ Host Star: {preset.hostStar.split(' ')[0]}
          </div>
        )}

        {projectedLabels.planet.visible && (
          <div
            style={{
              position: 'absolute',
              left: `${projectedLabels.planet.x}px`,
              top: `${projectedLabels.planet.y - 30}px`,
              transform: 'translate(-50%, -100%)',
            }}
            className="pointer-events-none px-2.5 py-1 rounded-lg bg-cyan-950/90 border border-cyan-500 text-cyan-300 text-[11px] font-mono font-bold shadow-lg backdrop-blur-sm whitespace-nowrap"
          >
            🪐 Planet: {preset.orbitingPlanet.split(' ')[0]}
          </div>
        )}

        {projectedLabels.earth.visible && (
          <div
            style={{
              position: 'absolute',
              left: `${projectedLabels.earth.x}px`,
              top: `${projectedLabels.earth.y + 25}px`,
              transform: 'translate(-50%, 0)',
            }}
            className="pointer-events-none px-2.5 py-1 rounded-lg bg-blue-950/90 border border-blue-500 text-blue-300 text-[11px] font-mono font-bold shadow-lg backdrop-blur-sm whitespace-nowrap"
          >
            🌍 Kepler Space Telescope / Earth
          </div>
        )}

        {/* HUD Overlay: Real-time Telemetry & Dynamic Explanation */}
        <div className="absolute top-4 left-4 bg-space-950/85 border border-slate-800 p-4 rounded-xl backdrop-blur-md text-xs font-mono pointer-events-none space-y-2 shadow-2xl max-w-sm">
          <div className="flex items-center gap-2 font-bold">
            <span
              className={`w-2.5 h-2.5 rounded-full ${
                telemetry.inTransit ? 'bg-rose-500 animate-ping' : 'bg-emerald-400'
              }`}
            ></span>
            <span className={telemetry.inTransit ? 'text-rose-400 font-extrabold' : 'text-emerald-400'}>
              {telemetry.inTransit ? `TRANSIT: ${telemetry.transitStage.toUpperCase()}` : 'OUT-OF-TRANSIT BASELINE'}
            </span>
          </div>

          <div className="text-slate-300 text-[11px] leading-relaxed bg-space-900/80 p-2 rounded-lg border border-slate-800">
            <span className="text-cyan-400 font-bold">What is happening:</span> {telemetry.stageExplanation}
          </div>

          <div className="grid grid-cols-2 gap-2 text-slate-300 pt-1">
            <div>
              Flux: <span className={telemetry.inTransit ? 'text-rose-400 font-bold' : 'text-white'}>{telemetry.currentFlux.toFixed(6)}</span>
            </div>
            <div>
              True Anomaly: <span className="text-cyan-300 font-bold">{telemetry.trueAnomalyDeg.toFixed(1)}°</span>
            </div>
            <div>
              Impact b: <span className="text-white font-bold">{impactParameter.toFixed(3)}</span>
            </div>
            <div>
              Depth: <span className="text-cyan-300 font-bold">{preset.depthPpm} ppm</span>
            </div>
          </div>
        </div>

        {/* In-Canvas Component Legend Overlay */}
        <div className="absolute bottom-4 right-4 bg-space-950/90 border border-slate-800 p-3 rounded-xl backdrop-blur-md text-[11px] font-mono shadow-2xl space-y-1.5 select-none">
          <div className="text-slate-400 font-bold mb-1 border-b border-slate-800 pb-1">3D VISUAL LEGEND</div>
          <div className="flex items-center gap-2 text-slate-300">
            <span className="w-2.5 h-2.5 rounded-full bg-amber-400"></span> Host Star (Center of Mass)
          </div>
          <div className="flex items-center gap-2 text-slate-300">
            <span className="w-2.5 h-2.5 rounded-full bg-cyan-400"></span> Orbiting Exoplanet (Scaled for clarity)
          </div>
          <div className="flex items-center gap-2 text-slate-300">
            <span className="w-3 h-0.5 bg-sky-500"></span> Orbital Path & Prograde Motion Arrows
          </div>
          <div className="flex items-center gap-2 text-slate-300">
            <span className="w-3 h-2 bg-sky-900/40 border border-sky-600/60 rounded-sm"></span> Orbital Plane (Tilt = {inclinationDeg.toFixed(1)}°)
          </div>
          <div className="flex items-center gap-2 text-slate-300">
            <span className="w-3 h-0.5 bg-cyan-400 border-t border-dashed"></span> Transit Chord on Star Disk
          </div>
          <div className="flex items-center gap-2 text-slate-300">
            <span className="w-2.5 h-2.5 rounded-full bg-blue-500"></span> Kepler Telescope / Earth Observer (+Z)
          </div>
        </div>

        {/* Playback Controls Float */}
        <div className="absolute bottom-4 left-4 flex items-center gap-2 bg-space-950/90 border border-slate-800 p-1.5 rounded-xl backdrop-blur-md shadow-2xl">
          <button
            onClick={() => setIsPlaying(!isPlaying)}
            disabled={isGuidedMode}
            className="p-2 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white disabled:opacity-40 transition-colors"
            title={isPlaying ? 'Pause Orbit' : 'Play Orbit'}
          >
            {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4 ml-0.5" />}
          </button>
          <button
            onClick={() => {
              if (sceneRef.current) sceneRef.current.currentAngle = 0;
            }}
            className="p-2 rounded-lg bg-space-800 hover:bg-space-700 text-slate-300 transition-colors"
            title="Reset to Ingress"
          >
            <RotateCcw className="w-4 h-4" />
          </button>
        </div>

        {/* Layer Toggles */}
        <div className="absolute top-4 right-4 flex flex-col gap-2 bg-space-950/85 border border-slate-800 p-2.5 rounded-xl backdrop-blur-md text-xs font-mono shadow-2xl">
          <label className="flex items-center gap-2 cursor-pointer text-slate-300 select-none">
            <input
              type="checkbox"
              checked={showOrbitalPlane}
              onChange={(e) => setShowOrbitalPlane(e.target.checked)}
              className="rounded bg-space-800 border-slate-700 text-cyan-500 focus:ring-0"
            />
            Orbital Plane
          </label>
          <label className="flex items-center gap-2 cursor-pointer text-slate-300 select-none">
            <input
              type="checkbox"
              checked={showTransitChord}
              onChange={(e) => setShowTransitChord(e.target.checked)}
              className="rounded bg-space-800 border-slate-700 text-cyan-500 focus:ring-0"
            />
            Transit Chord on Star
          </label>
          <label className="flex items-center gap-2 cursor-pointer text-slate-300 select-none">
            <input
              type="checkbox"
              checked={showSightline}
              onChange={(e) => setShowSightline(e.target.checked)}
              className="rounded bg-space-800 border-slate-700 text-cyan-500 focus:ring-0"
            />
            Kepler Sightline
          </label>
        </div>
      </div>

      {/* 4. Synchronized 2D Geometric Occultation Plot */}
      <div className="p-5 border border-slate-800 rounded-2xl bg-space-900 shadow-xl space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-xs font-mono text-slate-200">
            <span className="w-2 h-2 rounded-full bg-cyan-400"></span>
            <span className="font-bold">Synchronized 2D Geometric Transit Occultation Light Curve &bull; &#916;F(t)</span>
          </div>
          <div className="text-xs font-mono text-cyan-400">
            Theoretical Depth: {(Math.pow(radiusRatio, 2) * 1e6).toFixed(0)} ppm ({(Math.pow(radiusRatio, 2) * 100).toFixed(3)}%)
          </div>
        </div>

        {/* 2D Curve SVG */}
        <div className="relative h-28 bg-space-950 border border-slate-800 rounded-xl overflow-hidden p-3 select-none">
          <svg className="w-full h-full" viewBox="0 0 700 80" preserveAspectRatio="none">
            {/* Grid & Reference Lines */}
            <line x1="0" y1="16" x2="700" y2="16" stroke="#334155" strokeDasharray="3 3" strokeWidth="1" />
            <line x1="350" y1="0" x2="350" y2="80" stroke="#1E293B" strokeDasharray="2 2" strokeWidth="1" />

            {/* Baseline Label */}
            <text x="8" y="12" fill="#64748B" fontSize="9" fontFamily="JetBrains Mono">
              Baseline Flux = 1.000000
            </text>

            {/* Ingress transit dip path */}
            {(() => {
              const maxDip = Math.pow(radiusRatio, 2);
              const pathD = curvePoints.reduce((acc, pt, idx) => {
                const x = (idx / (curvePoints.length - 1)) * 700;
                const depthFrac = (1.0 - pt.flux) / (maxDip || 0.001);
                const y = 16 + depthFrac * 50;
                return idx === 0 ? `M ${x} ${y}` : `${acc} L ${x} ${y}`;
              }, '');

              return <path d={pathD} fill="none" stroke="#06B6D4" strokeWidth="2.5" />;
            })()}

            {/* Real-time moving indicator reflecting exact 3D planet position */}
            {(() => {
              let aNorm = telemetry.trueAnomalyDeg;
              if (aNorm > 180) aNorm -= 360;
              const currentX = 350 + (aNorm / 180) * 350;
              const maxDip = Math.pow(radiusRatio, 2);
              const depthFrac = (1.0 - telemetry.currentFlux) / (maxDip || 0.001);
              const currentY = 16 + depthFrac * 50;

              return (
                <g>
                  <line x1={currentX} y1="0" x2={currentX} y2="80" stroke="#38BDF8" strokeWidth="2" strokeDasharray="2 2" />
                  <circle
                    cx={currentX}
                    cy={currentY}
                    r="5"
                    fill="#38BDF8"
                    stroke="#FFFFFF"
                    strokeWidth="2"
                    className="filter drop-shadow-[0_0_6px_rgba(56,189,248,0.8)]"
                  />
                </g>
              );
            })()}
          </svg>
        </div>

        <div className="flex justify-between items-center text-[11px] font-mono text-slate-400 px-1">
          <span>&larr; Pre-Transit Phase (&#952; &lt; 0)</span>
          <span className="text-cyan-400 font-bold">&bull; Mid-Transit (&#952; = 0&deg;)</span>
          <span>Post-Transit Phase (&#952; &gt; 0) &rarr;</span>
        </div>
      </div>

      {/* 5. Scientific Sliders */}
      <div className="p-6 border border-slate-800 rounded-2xl bg-space-900 grid grid-cols-1 md:grid-cols-4 gap-6 text-xs font-mono">
        <div className="space-y-1.5">
          <div className="flex justify-between text-slate-300">
            <span>Inclination (i):</span>
            <span className="text-cyan-400 font-bold">{inclinationDeg.toFixed(1)}°</span>
          </div>
          <input
            type="range"
            min="75.0"
            max="90.0"
            step="0.1"
            value={inclinationDeg}
            onChange={(e) => setInclinationDeg(parseFloat(e.target.value))}
            className="w-full accent-cyan-500 bg-space-950 h-1.5 rounded cursor-pointer"
          />
          <p className="text-[10px] text-slate-500">90° = Edge-on transit chord</p>
        </div>

        <div className="space-y-1.5">
          <div className="flex justify-between text-slate-300">
            <span>Planet Radius (Rp/R*):</span>
            <span className="text-cyan-400 font-bold">{radiusRatio.toFixed(3)}</span>
          </div>
          <input
            type="range"
            min="0.02"
            max="0.20"
            step="0.005"
            value={radiusRatio}
            onChange={(e) => setRadiusRatio(parseFloat(e.target.value))}
            className="w-full accent-cyan-500 bg-space-950 h-1.5 rounded cursor-pointer"
          />
          <p className="text-[10px] text-slate-500">Transit depth ∝ (Rp/R*)²</p>
        </div>

        <div className="space-y-1.5">
          <div className="flex justify-between text-slate-300">
            <span>Semi-major Axis (a/R*):</span>
            <span className="text-cyan-400 font-bold">{(semiMajorAxis / starRadius).toFixed(1)}</span>
          </div>
          <input
            type="range"
            min="6.0"
            max="24.0"
            step="0.5"
            value={semiMajorAxis}
            onChange={(e) => setSemiMajorAxis(parseFloat(e.target.value))}
            className="w-full accent-cyan-500 bg-space-950 h-1.5 rounded cursor-pointer"
          />
          <p className="text-[10px] text-slate-500">Orbital distance scale</p>
        </div>

        <div className="space-y-1.5">
          <div className="flex justify-between text-slate-300">
            <span>Simulation Speed:</span>
            <span className="text-cyan-400 font-bold">{orbitalSpeed.toFixed(1)}x</span>
          </div>
          <input
            type="range"
            min="0.2"
            max="3.0"
            step="0.1"
            value={orbitalSpeed}
            onChange={(e) => setOrbitalSpeed(parseFloat(e.target.value))}
            className="w-full accent-cyan-500 bg-space-950 h-1.5 rounded cursor-pointer"
          />
          <p className="text-[10px] text-slate-500">Playback animation speed</p>
        </div>
      </div>
    </div>
  );
};

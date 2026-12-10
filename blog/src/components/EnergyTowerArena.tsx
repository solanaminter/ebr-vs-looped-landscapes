import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { Play, Pause, RotateCcw, Zap, Layers, Activity, ShieldCheck, AlertTriangle } from "lucide-react";

export interface ShowcaseBlock {
  w: number;
  d: number;
  h: number;
  mass: number;
  yaw: number;
}

export interface ShowcaseStep {
  step: number;
  stable: boolean;
  torque: number;
  overhang: number;
  mse: number;
  energy: number;
  xy: [number, number][];
}

export interface ShowcaseTrajectory {
  uv: [number, number][];
  steps: ShowcaseStep[];
}

export interface ShowcaseCase {
  id: string;
  title: string;
  n_blocks: number;
  dataset_index: number;
  kick_step: number;
  kick_sigma: number;
  blocks: ShowcaseBlock[];
  target_xy: [number, number][];
  surface: {
    grid_n: number;
    bound: number;
    e_min: number;
    e_max: number;
    values: number[][];
  };
  trajectories: {
    ebr_clean: ShowcaseTrajectory;
    ebr_kick: ShowcaseTrajectory;
    looped_clean: ShowcaseTrajectory;
    looped_kick: ShowcaseTrajectory;
  };
}

interface Props {
  cases: ShowcaseCase[];
}

function energyToColor(t: number): THREE.Color {
  // Deep valley (0) -> electric sapphire -> violet -> warm amber ridge (1)
  const clamped = Math.max(0, Math.min(1, t));
  const c = new THREE.Color();
  if (clamped < 0.35) {
    c.lerpColors(new THREE.Color("#0B2545"), new THREE.Color("#0284C7"), clamped / 0.35);
  } else if (clamped < 0.7) {
    c.lerpColors(new THREE.Color("#0284C7"), new THREE.Color("#7C3AED"), (clamped - 0.35) / 0.35);
  } else {
    c.lerpColors(new THREE.Color("#7C3AED"), new THREE.Color("#F43F5E"), (clamped - 0.7) / 0.3);
  }
  return c;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export const EnergyTowerArena: React.FC<Props> = ({ cases }) => {
  const [caseIdx, setCaseIdx] = useState(0);
  const [perturbed, setPerturbed] = useState(true);
  const [stepFloat, setStepFloat] = useState(0);
  const [playing, setPlaying] = useState(true);

  const leftMountRef = useRef<HTMLDivElement | null>(null);
  const rightMountRef = useRef<HTMLDivElement | null>(null);

  // Refs for animation loop so Three.js runs at silky 60fps without re-mounting
  const stepRef = useRef(0);
  const playingRef = useRef(true);
  const perturbedRef = useRef(true);
  const caseRef = useRef<ShowcaseCase>(cases[0]);

  useEffect(() => {
    playingRef.current = playing;
  }, [playing]);

  useEffect(() => {
    perturbedRef.current = perturbed;
  }, [perturbed]);

  useEffect(() => {
    caseRef.current = cases[caseIdx];
    stepRef.current = 0;
    setStepFloat(0);
  }, [caseIdx, cases]);

  // Smooth playback timer
  useEffect(() => {
    let rafId = 0;
    let lastTime = performance.now();
    const tick = (now: number) => {
      const dt = Math.min(0.05, (now - lastTime) / 1000);
      lastTime = now;
      if (playingRef.current) {
        let next = stepRef.current + dt * 2.6;
        if (next > 24.8) next = 0;
        stepRef.current = next;
        setStepFloat(Math.min(24, next));
      }
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, []);

  // LEFT CANVAS: 3D Topographic Learned Energy Surface + Glowing Trajectories
  useEffect(() => {
    const mount = leftMountRef.current;
    if (!mount) return;
    const activeCase = cases[caseIdx];

    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#070C18");
    scene.fog = new THREE.FogExp2("#070C18", 0.055);

    const width = mount.clientWidth || 520;
    const height = mount.clientHeight || 420;
    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 100);
    camera.position.set(5.4, 4.6, 5.6);

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    mount.innerHTML = "";
    mount.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.target.set(0, 0.7, 0);
    controls.minDistance = 3.2;
    controls.maxDistance = 12;

    // Lights
    scene.add(new THREE.AmbientLight("#94A3B8", 0.85));
    const dirLight = new THREE.DirectionalLight("#E0F2FE", 1.3);
    dirLight.position.set(5, 9, 6);
    scene.add(dirLight);
    const rimLight = new THREE.PointLight("#38BDF8", 1.8, 16);
    rimLight.position.set(-4, 4, -4);
    scene.add(rimLight);

    // Build 3D Energy Surface Mesh from real evaluated E_theta(x, y)
    const { grid_n, bound, e_min, e_max, values } = activeCase.surface;
    const eRange = Math.max(1e-4, e_max - e_min);
    const surfSize = 5.4;
    const heightScale = 2.15;

    const geom = new THREE.PlaneGeometry(surfSize, surfSize, grid_n - 1, grid_n - 1);
    geom.rotateX(-Math.PI / 2);
    const posAttr = geom.attributes.position;
    const colors = new Float32Array(posAttr.count * 3);

    for (let iz = 0; iz < grid_n; iz++) {
      for (let ix = 0; ix < grid_n; ix++) {
        const idx = iz * grid_n + ix;
        const normE = Math.pow(Math.max(0, Math.min(1, (values[iz][ix] - e_min) / eRange)), 0.72);
        posAttr.setY(idx, normE * heightScale);
        const col = energyToColor(normE);
        colors[idx * 3] = col.r;
        colors[idx * 3 + 1] = col.g;
        colors[idx * 3 + 2] = col.b;
      }
    }
    geom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    geom.computeVertexNormals();

    const surfMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.35,
      metalness: 0.18,
      transparent: true,
      opacity: 0.92,
      side: THREE.DoubleSide,
    });
    const surfMesh = new THREE.Mesh(geom, surfMat);
    scene.add(surfMesh);

    const wireMat = new THREE.MeshBasicMaterial({
      color: "#94A3B8",
      wireframe: true,
      transparent: true,
      opacity: 0.13,
    });
    const wireMesh = new THREE.Mesh(geom, wireMat);
    wireMesh.position.y = 0.008;
    scene.add(wireMesh);

    // Subtle reference floor grid
    const gridHelper = new THREE.GridHelper(6.6, 16, "#1E293B", "#0F172A");
    gridHelper.position.y = -0.05;
    scene.add(gridHelper);

    // Helper: map (u, v, energy) -> 3D world point just above surface
    const uvToWorld = (u: number, v: number, energyVal: number): THREE.Vector3 => {
      const wx = (u / bound) * (surfSize * 0.5);
      const wz = (v / bound) * (surfSize * 0.5);
      const normE = Math.pow(Math.max(0, Math.min(1.15, (energyVal - e_min) / eRange)), 0.72);
      const wy = normE * heightScale + 0.13;
      return new THREE.Vector3(wx, wy, wz);
    };

    // Gold equilibrium star beacon at (0, 0)
    const centerE = values[Math.floor(grid_n / 2)][Math.floor(grid_n / 2)];
    const eqPos = uvToWorld(0, 0, centerE);
    const beacon = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.13, 0),
      new THREE.MeshStandardMaterial({ color: "#FACC15", emissive: "#EAB308", emissiveIntensity: 0.9, roughness: 0.2 })
    );
    beacon.position.copy(eqPos);
    scene.add(beacon);

    // Trajectory lines + glowing head orbs for EBR (cyan) & Looped (coral)
    const maxPts = 25;
    const ebrLineGeo = new THREE.BufferGeometry();
    ebrLineGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(maxPts * 3), 3));
    const ebrLine = new THREE.Line(ebrLineGeo, new THREE.LineBasicMaterial({ color: "#38BDF8", linewidth: 2 }));
    scene.add(ebrLine);

    const loopLineGeo = new THREE.BufferGeometry();
    loopLineGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(maxPts * 3), 3));
    const loopLine = new THREE.Line(loopLineGeo, new THREE.LineBasicMaterial({ color: "#FB7185", linewidth: 2 }));
    scene.add(loopLine);

    const ebrOrb = new THREE.Mesh(
      new THREE.SphereGeometry(0.125, 24, 24),
      new THREE.MeshStandardMaterial({ color: "#38BDF8", emissive: "#0284C7", emissiveIntensity: 1.4, roughness: 0.15 })
    );
    scene.add(ebrOrb);

    const loopOrb = new THREE.Mesh(
      new THREE.SphereGeometry(0.125, 24, 24),
      new THREE.MeshStandardMaterial({ color: "#FB7185", emissive: "#E11D48", emissiveIntensity: 1.4, roughness: 0.15 })
    );
    scene.add(loopOrb);

    // Red shockwave ring for perturbation kick at t=8
    const shockRing = new THREE.Mesh(
      new THREE.RingGeometry(0.18, 0.26, 32),
      new THREE.MeshBasicMaterial({ color: "#EF4444", side: THREE.DoubleSide, transparent: true, opacity: 0.0 })
    );
    shockRing.rotation.x = -Math.PI / 2;
    scene.add(shockRing);

    const handleResize = () => {
      if (!mount) return;
      const w = mount.clientWidth || 520;
      const h = mount.clientHeight || 420;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener("resize", handleResize);

    let animId = 0;
    const animate = (time: number) => {
      animId = requestAnimationFrame(animate);
      controls.update();

      const c = caseRef.current;
      const isKick = perturbedRef.current;
      const ebrTr = isKick ? c.trajectories.ebr_kick : c.trajectories.ebr_clean;
      const loopTr = isKick ? c.trajectories.looped_kick : c.trajectories.looped_clean;

      const sClamped = Math.max(0, Math.min(24, stepRef.current));
      const i0 = Math.floor(sClamped);
      const i1 = Math.min(24, i0 + 1);
      const frac = sClamped - i0;

      // Update EBR trail & orb
      const ebrPosArr = ebrLineGeo.attributes.position.array as Float32Array;
      for (let t = 0; t <= i0; t++) {
        const p = uvToWorld(ebrTr.uv[t][0], ebrTr.uv[t][1], ebrTr.steps[t].energy);
        ebrPosArr[t * 3] = p.x;
        ebrPosArr[t * 3 + 1] = p.y;
        ebrPosArr[t * 3 + 2] = p.z;
      }
      const ebrCur = uvToWorld(
        lerp(ebrTr.uv[i0][0], ebrTr.uv[i1][0], frac),
        lerp(ebrTr.uv[i0][1], ebrTr.uv[i1][1], frac),
        lerp(ebrTr.steps[i0].energy, ebrTr.steps[i1].energy, frac)
      );
      ebrOrb.position.copy(ebrCur);
      if (i0 + 1 < maxPts) {
        ebrPosArr[(i0 + 1) * 3] = ebrCur.x;
        ebrPosArr[(i0 + 1) * 3 + 1] = ebrCur.y;
        ebrPosArr[(i0 + 1) * 3 + 2] = ebrCur.z;
        ebrLineGeo.setDrawRange(0, i0 + 2);
      } else {
        ebrLineGeo.setDrawRange(0, maxPts);
      }
      ebrLineGeo.attributes.position.needsUpdate = true;

      // Update Looped trail & orb
      const loopPosArr = loopLineGeo.attributes.position.array as Float32Array;
      for (let t = 0; t <= i0; t++) {
        const p = uvToWorld(loopTr.uv[t][0], loopTr.uv[t][1], loopTr.steps[t].energy);
        loopPosArr[t * 3] = p.x;
        loopPosArr[t * 3 + 1] = p.y;
        loopPosArr[t * 3 + 2] = p.z;
      }
      const loopCur = uvToWorld(
        lerp(loopTr.uv[i0][0], loopTr.uv[i1][0], frac),
        lerp(loopTr.uv[i0][1], loopTr.uv[i1][1], frac),
        lerp(loopTr.steps[i0].energy, loopTr.steps[i1].energy, frac)
      );
      loopOrb.position.copy(loopCur);
      if (i0 + 1 < maxPts) {
        loopPosArr[(i0 + 1) * 3] = loopCur.x;
        loopPosArr[(i0 + 1) * 3 + 1] = loopCur.y;
        loopPosArr[(i0 + 1) * 3 + 2] = loopCur.z;
        loopLineGeo.setDrawRange(0, i0 + 2);
      } else {
        loopLineGeo.setDrawRange(0, maxPts);
      }
      loopLineGeo.attributes.position.needsUpdate = true;

      // Kick shockwave animation around t = 8
      if (isKick && sClamped >= 7.8 && sClamped <= 10.5) {
        const kProg = (sClamped - 7.8) / 2.7;
        const kPos = uvToWorld(ebrTr.uv[8][0], ebrTr.uv[8][1], ebrTr.steps[8].energy);
        shockRing.position.copy(kPos);
        shockRing.scale.setScalar(1 + kProg * 4.5);
        (shockRing.material as THREE.MeshBasicMaterial).opacity = Math.max(0, 0.9 * (1 - kProg));
      } else {
        (shockRing.material as THREE.MeshBasicMaterial).opacity = 0;
      }

      beacon.rotation.y = time * 0.0018;
      renderer.render(scene, camera);
    };
    animId = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(animId);
      window.removeEventListener("resize", handleResize);
      controls.dispose();
      renderer.dispose();
    };
  }, [caseIdx, cases]);

  // RIGHT CANVAS: Synced Dual 3D Rigid-Body Block Towers (EBR vs Looped)
  useEffect(() => {
    const mount = rightMountRef.current;
    if (!mount) return;
    const activeCase = cases[caseIdx];

    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#070C18");
    scene.fog = new THREE.FogExp2("#070C18", 0.045);

    const width = mount.clientWidth || 520;
    const height = mount.clientHeight || 420;
    const camera = new THREE.PerspectiveCamera(40, width / height, 0.1, 100);
    camera.position.set(0.0, 3.6, 7.6);

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    mount.innerHTML = "";
    mount.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.target.set(0, 1.55, 0);
    controls.minDistance = 4.2;
    controls.maxDistance = 14;

    // Studio lighting
    scene.add(new THREE.AmbientLight("#CBD5E1", 0.72));
    const keyLight = new THREE.DirectionalLight("#F8FAFC", 1.35);
    keyLight.position.set(4, 10, 6);
    keyLight.castShadow = true;
    scene.add(keyLight);
    const fillCyan = new THREE.PointLight("#38BDF8", 1.4, 14);
    fillCyan.position.set(-4, 3.5, 3);
    scene.add(fillCyan);
    const fillRose = new THREE.PointLight("#FB7185", 1.2, 14);
    fillRose.position.set(4, 3.5, 3);
    scene.add(fillRose);

    // Laboratory floor
    const floor = new THREE.Mesh(
      new THREE.PlaneGeometry(18, 12),
      new THREE.MeshStandardMaterial({ color: "#0B1120", roughness: 0.85, metalness: 0.1 })
    );
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    scene.add(floor);

    const floorGrid = new THREE.GridHelper(14, 24, "#1E293B", "#0F172A");
    floorGrid.position.y = 0.005;
    scene.add(floorGrid);

    const towerOffsetX = 2.05;

    // Create pedestals & status glow rings
    const makePedestal = (xCenter: number, accentColor: string) => {
      const grp = new THREE.Group();
      grp.position.set(xCenter, 0, 0);
      const base = new THREE.Mesh(
        new THREE.CylinderGeometry(1.45, 1.55, 0.12, 36),
        new THREE.MeshStandardMaterial({ color: "#111827", roughness: 0.4, metalness: 0.4 })
      );
      base.position.y = 0.06;
      base.receiveShadow = true;
      grp.add(base);

      const ringMat = new THREE.MeshBasicMaterial({ color: accentColor, side: THREE.DoubleSide });
      const ring = new THREE.Mesh(new THREE.RingGeometry(1.48, 1.58, 48), ringMat);
      ring.rotation.x = -Math.PI / 2;
      ring.position.y = 0.125;
      grp.add(ring);
      scene.add(grp);
      return { grp, ringMat };
    };

    const ebrPed = makePedestal(-towerOffsetX, "#38BDF8");
    const loopPed = makePedestal(towerOffsetX, "#FB7185");

    // Precompute vertical y centers for each block
    const blockYCenters: number[] = [];
    let cumY = 0.12;
    for (const b of activeCase.blocks) {
      blockYCenters.push(cumY + b.h * 0.5);
      cumY += b.h;
    }

    // Build block meshes for EBR tower (left) and Looped tower (right)
    const buildTowerBlocks = (xCenter: number, palette: "cyan" | "rose") => {
      const group = new THREE.Group();
      group.position.set(xCenter, 0, 0);
      const meshes: THREE.Mesh[] = [];

      activeCase.blocks.forEach((b, idx) => {
        const massNorm = Math.min(1, Math.max(0, (b.mass - 0.4) / 1.8));
        const col = new THREE.Color();
        if (palette === "cyan") {
          col.lerpColors(new THREE.Color("#1E3A5F"), new THREE.Color("#38BDF8"), 0.25 + 0.65 * massNorm);
        } else {
          col.lerpColors(new THREE.Color("#4C1D3D"), new THREE.Color("#FB7185"), 0.25 + 0.65 * massNorm);
        }

        const geo = new THREE.BoxGeometry(b.w, b.h * 0.96, b.d);
        const mat = new THREE.MeshStandardMaterial({
          color: col,
          roughness: 0.28,
          metalness: 0.25,
        });
        const mesh = new THREE.Mesh(geo, mat);
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        mesh.rotation.y = -b.yaw;
        mesh.position.set(0, blockYCenters[idx], 0);

        // Crisp bevel edge wireframe
        const edges = new THREE.LineSegments(
          new THREE.EdgesGeometry(geo),
          new THREE.LineBasicMaterial({ color: palette === "cyan" ? "#BAE6FD" : "#FECDD3", transparent: true, opacity: 0.45 })
        );
        mesh.add(edges);

        group.add(mesh);
        meshes.push(mesh);
      });

      scene.add(group);
      return { group, meshes };
    };

    const ebrTower = buildTowerBlocks(-towerOffsetX, "cyan");
    const loopTower = buildTowerBlocks(towerOffsetX, "rose");

    const handleResize = () => {
      if (!mount) return;
      const w = mount.clientWidth || 520;
      const h = mount.clientHeight || 420;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener("resize", handleResize);

    let animId = 0;
    const animate = () => {
      animId = requestAnimationFrame(animate);
      controls.update();

      const c = caseRef.current;
      const isKick = perturbedRef.current;
      const ebrTr = isKick ? c.trajectories.ebr_kick : c.trajectories.ebr_clean;
      const loopTr = isKick ? c.trajectories.looped_kick : c.trajectories.looped_clean;

      const sClamped = Math.max(0, Math.min(24, stepRef.current));
      const i0 = Math.floor(sClamped);
      const i1 = Math.min(24, i0 + 1);
      const frac = sClamped - i0;

      const updateTower = (
        tower: { group: THREE.Group; meshes: THREE.Mesh[] },
        ringMat: THREE.MeshBasicMaterial,
        tr: ShowcaseTrajectory,
        stableHex: string
      ) => {
        const st0 = tr.steps[i0];
        const st1 = tr.steps[i1];
        const torque = lerp(st0.torque, st1.torque, frac);
        const overhang = lerp(st0.overhang, st1.overhang, frac);
        const isStable = st0.stable && (frac < 0.5 || st1.stable);

        // Visual topple tilt proportional to real physical torque violation
        const tiltAngle = isStable ? 0 : Math.min(0.42, overhang * 0.68);
        // Compute top-block drift direction for tilt axis
        const topIdx = c.n_blocks - 1;
        const topX = lerp(st0.xy[topIdx][0], st1.xy[topIdx][0], frac);
        const topZ = lerp(st0.xy[topIdx][1], st1.xy[topIdx][1], frac);
        const normDir = Math.hypot(topX, topZ) + 1e-4;

        for (let i = 0; i < c.n_blocks; i++) {
          const x = lerp(st0.xy[i][0], st1.xy[i][0], frac);
          const z = lerp(st0.xy[i][1], st1.xy[i][1], frac);
          const m = tower.meshes[i];
          const heightFactor = i / Math.max(1, c.n_blocks - 1);
          m.position.set(x, blockYCenters[i], z);
          // Progressive lean on unstable towers so viewers immediately see toppling instability
          m.rotation.z = -tiltAngle * heightFactor * (topX / normDir);
          m.rotation.x = tiltAngle * heightFactor * (topZ / normDir);
          m.rotation.y = -c.blocks[i].yaw;
        }

        ringMat.color.set(isStable ? stableHex : torque > 0.4 ? "#EF4444" : "#F59E0B");
      };

      updateTower(ebrTower, ebrPed.ringMat, ebrTr, "#22D3EE");
      updateTower(loopTower, loopPed.ringMat, loopTr, "#34D399");

      renderer.render(scene, camera);
    };
    animId = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(animId);
      window.removeEventListener("resize", handleResize);
      controls.dispose();
      renderer.dispose();
    };
  }, [caseIdx, cases]);

  const activeCase = cases[caseIdx];
  const curStepIdx = Math.min(24, Math.max(0, Math.round(stepFloat)));
  const ebrCur = (perturbed ? activeCase.trajectories.ebr_kick : activeCase.trajectories.ebr_clean).steps[curStepIdx];
  const loopCur = (perturbed ? activeCase.trajectories.looped_kick : activeCase.trajectories.looped_clean).steps[curStepIdx];

  return (
    <div className="rounded-2xl border border-slate-800/90 bg-[#0B1120]/90 shadow-2xl shadow-sky-950/30 overflow-hidden">
      {/* Top Control Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/90 px-5 py-3.5 bg-slate-950/70">
        <div className="flex items-center gap-2.5">
          <span className="inline-flex h-2.5 w-2.5 rounded-full bg-sky-400 shadow-[0_0_10px_#38bdf8]" />
          <h3 className="text-sm font-semibold tracking-wide text-slate-100 uppercase">
            Interactive 3D Energy Basin &amp; Rigid-Body Physics Arena
          </h3>
          <span className="hidden sm:inline-block rounded-full bg-sky-500/15 border border-sky-500/30 px-2.5 py-0.5 text-[11px] font-mono text-sky-300">
            100% Real Model Rollouts
          </span>
        </div>

        {/* Case selector */}
        <div className="flex flex-wrap items-center gap-1.5">
          {cases.map((c, idx) => (
            <button
              key={c.id}
              onClick={() => setCaseIdx(idx)}
              className={`rounded-lg px-2.5 py-1 text-xs font-medium transition ${
                idx === caseIdx
                  ? "bg-sky-500/20 text-sky-200 border border-sky-400/50"
                  : "bg-slate-900 text-slate-400 border border-slate-800 hover:text-slate-200 hover:border-slate-700"
              }`}
            >
              {c.title.split(" (")[0]}
            </button>
          ))}
        </div>
      </div>

      {/* Dual 3D Viewports */}
      <div className="grid grid-cols-1 lg:grid-cols-2 divide-y lg:divide-y-0 lg:divide-x divide-slate-800/80">
        {/* Left: Energy Landscape */}
        <div className="relative h-[380px] sm:h-[420px]">
          <div ref={leftMountRef} className="h-full w-full cursor-grab active:cursor-grabbing" />
          <div className="pointer-events-none absolute left-4 top-3 flex flex-col gap-1.5">
            <div className="rounded-lg bg-slate-950/80 backdrop-blur px-3 py-1.5 border border-slate-800/80">
              <div className="text-[11px] font-mono uppercase tracking-wider text-slate-400">
                Learned Energy Surface E<sub>θ</sub>(x, y)
              </div>
              <div className="flex items-center gap-3 mt-1 text-xs">
                <span className="flex items-center gap-1.5 text-sky-300 font-medium">
                  <span className="h-2 w-2 rounded-full bg-sky-400" /> EBR (Hopfield)
                </span>
                <span className="flex items-center gap-1.5 text-rose-300 font-medium">
                  <span className="h-2 w-2 rounded-full bg-rose-400" /> Looped
                </span>
                <span className="flex items-center gap-1.5 text-amber-300 font-medium">
                  <span className="h-2 w-2 rotate-45 bg-amber-400" /> y*
                </span>
              </div>
            </div>
          </div>
          <div className="pointer-events-none absolute bottom-3 left-4 text-[11px] font-mono text-slate-500">
            Drag to orbit · Scroll to zoom
          </div>
        </div>

        {/* Right: Dual 3D Block Towers */}
        <div className="relative h-[380px] sm:h-[420px]">
          <div ref={rightMountRef} className="h-full w-full cursor-grab active:cursor-grabbing" />
          <div className="pointer-events-none absolute inset-x-4 top-3 flex justify-between gap-2">
            <div className="rounded-lg bg-slate-950/85 backdrop-blur px-3 py-1.5 border border-sky-500/40">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-sky-300">
                {ebrCur.stable ? <ShieldCheck className="h-3.5 w-3.5 text-cyan-400" /> : <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />}
                EBR Tower · {ebrCur.stable ? "STABLE" : "UNSTABLE"}
              </div>
              <div className="text-[11px] font-mono text-slate-400 mt-0.5">
                Torque: <span className={ebrCur.torque === 0 ? "text-cyan-300" : "text-amber-300"}>{ebrCur.torque.toFixed(3)}</span> · E: {ebrCur.energy.toFixed(2)}
              </div>
            </div>
            <div className="rounded-lg bg-slate-950/85 backdrop-blur px-3 py-1.5 border border-rose-500/40 text-right">
              <div className="flex items-center justify-end gap-1.5 text-xs font-semibold text-rose-300">
                Looped Tower · {loopCur.stable ? "STABLE" : "TOPPLING"}
                {loopCur.stable ? <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" /> : <AlertTriangle className="h-3.5 w-3.5 text-rose-400" />}
              </div>
              <div className="text-[11px] font-mono text-slate-400 mt-0.5">
                Torque: <span className={loopCur.torque === 0 ? "text-emerald-300" : "text-rose-400"}>{loopCur.torque.toFixed(3)}</span> · E: {loopCur.energy.toFixed(2)}
              </div>
            </div>
          </div>
          <div className="pointer-events-none absolute bottom-3 right-4 text-[11px] font-mono text-slate-500">
            {activeCase.n_blocks} Rigid Blocks · Exact CoM Torque Physics
          </div>
        </div>
      </div>

      {/* Interactive Scrubber & Perturbation Controls */}
      <div className="border-t border-slate-800/90 bg-slate-950/85 px-5 py-4">
        <div className="flex flex-col md:flex-row md:items-center gap-4">
          {/* Play / Reset / Kick */}
          <div className="flex items-center gap-2 shrink-0">
            <button
              onClick={() => setPlaying((p) => !p)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold px-3.5 py-2 text-xs transition shadow-lg shadow-sky-500/20"
            >
              {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
              {playing ? "Pause" : "Play"}
            </button>
            <button
              onClick={() => {
                stepRef.current = 0;
                setStepFloat(0);
              }}
              className="inline-flex items-center gap-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 px-3 py-2 text-xs font-medium transition"
              title="Reset to L=0"
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
            <button
              onClick={() => {
                setPerturbed((v) => !v);
                stepRef.current = 0;
                setStepFloat(0);
                setPlaying(true);
              }}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold border transition ${
                perturbed
                  ? "bg-rose-500/20 border-rose-500/60 text-rose-200 shadow-lg shadow-rose-500/15"
                  : "bg-slate-900 border-slate-700 text-slate-300 hover:border-rose-500/50"
              }`}
            >
              <Zap className={`h-3.5 w-3.5 ${perturbed ? "text-rose-400" : "text-slate-400"}`} />
              {perturbed ? "Perturbation Kick ON (t=8, σ=0.50)" : "Inject Perturbation (t=8)"}
            </button>
          </div>

          {/* Step Scrubber */}
          <div className="flex-1 flex flex-col gap-1">
            <div className="flex items-center justify-between text-xs font-mono">
              <span className="text-slate-300">
                Reasoning Step <span className="text-sky-300 font-bold">L = {curStepIdx}</span> / 24
                {curStepIdx > 6 && (
                  <span className="ml-2 rounded bg-amber-500/15 border border-amber-500/30 px-1.5 py-0.5 text-[10px] text-amber-300">
                    OOD DEPTH ({(curStepIdx / 6).toFixed(1)}× TRAIN)
                  </span>
                )}
              </span>
              <span className="text-slate-500 hidden sm:inline">
                Train L=6 · {perturbed ? "Kick L=8 · " : ""}Max L=24
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={24}
              step={0.1}
              value={stepFloat}
              onChange={(e) => {
                const v = parseFloat(e.target.value);
                setPlaying(false);
                stepRef.current = v;
                setStepFloat(v);
              }}
              className="step-slider w-full"
            />
          </div>
        </div>

        {/* Live Telemetry Strip */}
        <div className="mt-3.5 grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-xs font-mono">
          <div className="rounded-lg bg-slate-900/90 border border-slate-800 px-3 py-2">
            <div className="text-[10px] text-slate-400 flex items-center gap-1"><Layers className="h-3 w-3 text-sky-400" /> EBR MSE to y*</div>
            <div className="text-sm font-semibold text-sky-300 mt-0.5">{ebrCur.mse.toFixed(4)}</div>
          </div>
          <div className="rounded-lg bg-slate-900/90 border border-slate-800 px-3 py-2">
            <div className="text-[10px] text-slate-400 flex items-center gap-1"><Layers className="h-3 w-3 text-rose-400" /> Looped MSE to y*</div>
            <div className="text-sm font-semibold text-rose-300 mt-0.5">{loopCur.mse.toFixed(4)}</div>
          </div>
          <div className="rounded-lg bg-slate-900/90 border border-slate-800 px-3 py-2">
            <div className="text-[10px] text-slate-400 flex items-center gap-1"><Activity className="h-3 w-3 text-sky-400" /> EBR Max Overhang</div>
            <div className="text-sm font-semibold text-cyan-300 mt-0.5">{ebrCur.overhang.toFixed(4)}</div>
          </div>
          <div className="rounded-lg bg-slate-900/90 border border-slate-800 px-3 py-2">
            <div className="text-[10px] text-slate-400 flex items-center gap-1"><Activity className="h-3 w-3 text-rose-400" /> Looped Max Overhang</div>
            <div className="text-sm font-semibold text-rose-300 mt-0.5">{loopCur.overhang.toFixed(4)}</div>
          </div>
        </div>
      </div>
    </div>
  );
};

import * as THREE from 'three';

export interface LabMaterialSet {
  chassisWhite: THREE.MeshPhysicalMaterial;
  anodizedDark: THREE.MeshStandardMaterial;
  machinedAluminum: THREE.MeshPhysicalMaterial;
  accentCobalt: THREE.MeshStandardMaterial;
  accentSlate: THREE.MeshStandardMaterial;
  rubberGrip: THREE.MeshStandardMaterial;
  cameraLens: THREE.MeshPhysicalMaterial;
  gantryRail: THREE.MeshStandardMaterial;
  benchSimMat: THREE.MeshStandardMaterial;
  benchRealMat: THREE.MeshStandardMaterial;
  contactShadowMat: THREE.MeshBasicMaterial;
  goalPadMat: THREE.MeshStandardMaterial;
  goalGhostMat: THREE.MeshBasicMaterial;
  blockCobalt: THREE.MeshPhysicalMaterial;
  blockAmber: THREE.MeshPhysicalMaterial;
  blockCeramic: THREE.MeshPhysicalMaterial;
  socketAluminum: THREE.MeshPhysicalMaterial;
  markerBody: THREE.MeshPhysicalMaterial;
  markerTip: THREE.MeshStandardMaterial;
  cubeMaterials: THREE.MeshStandardMaterial[];
  dispose: () => void;
}

function createOpticalBenchTexture(isRealLab: boolean, maxAniso: number): THREE.CanvasTexture {
  const size = 1024;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;

  if (!isRealLab) {
    // Clean synthetic optical breadboard simulation surface
    ctx.fillStyle = '#151a24';
    ctx.fillRect(0, 0, size, size);

    // Subtle brushed grain
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.015)';
    for (let y = 0; y < size; y += 3) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(size, y);
      ctx.stroke();
    }

    // Major metric grid (64px)
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
    ctx.lineWidth = 1.5;
    for (let i = 0; i <= size; i += 64) {
      ctx.beginPath();
      ctx.moveTo(i, 0);
      ctx.lineTo(i, size);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, i);
      ctx.lineTo(size, i);
      ctx.stroke();
    }

    // Minor subgrid (32px)
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.05)';
    ctx.lineWidth = 1;
    for (let i = 32; i < size; i += 64) {
      ctx.beginPath();
      ctx.moveTo(i, 0);
      ctx.lineTo(i, size);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, i);
      ctx.lineTo(size, i);
      ctx.stroke();
    }

    // M6 tapped mounting holes at grid intersections
    for (let x = 32; x < size; x += 64) {
      for (let y = 32; y < size; y += 64) {
        ctx.fillStyle = '#0a0d13';
        ctx.beginPath();
        ctx.arc(x, y, 3.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = 'rgba(203, 213, 225, 0.14)';
        ctx.lineWidth = 0.8;
        ctx.stroke();
      }
    }

    // Workspace active manipulation boundary box
    ctx.strokeStyle = 'rgba(59, 130, 246, 0.42)';
    ctx.lineWidth = 2.5;
    ctx.setLineDash([12, 8]);
    ctx.strokeRect(140, 240, size - 280, size - 390);
    ctx.setLineDash([]);

    // Corner calibration crosshairs
    const corners = [
      [140, 240],
      [size - 140, 240],
      [140, size - 150],
      [size - 140, size - 150],
    ];
    ctx.strokeStyle = 'rgba(96, 165, 250, 0.7)';
    ctx.lineWidth = 2;
    for (const [cx, cy] of corners) {
      ctx.beginPath();
      ctx.moveTo(cx - 14, cy);
      ctx.lineTo(cx + 14, cy);
      ctx.moveTo(cx, cy - 14);
      ctx.lineTo(cx, cy + 14);
      ctx.stroke();
    }
  } else {
    // Zero-shot real-world lab workbench (matte warm-neutral composite mat with subtle wear & tape markers)
    ctx.fillStyle = '#252930';
    ctx.fillRect(0, 0, size, size);

    // Subtle real-world matte texture noise
    for (let i = 0; i < 6500; i++) {
      const rx = (i * 1973) % size;
      const ry = (i * 4127) % size;
      const shade = i % 2 === 0 ? 'rgba(255,255,255,0.025)' : 'rgba(0,0,0,0.04)';
      ctx.fillStyle = shade;
      ctx.fillRect(rx, ry, 3, 2);
    }

    // Fine rubber cutting-mat lines
    ctx.strokeStyle = 'rgba(226, 232, 240, 0.08)';
    ctx.lineWidth = 1;
    for (let i = 0; i <= size; i += 64) {
      ctx.beginPath();
      ctx.moveTo(i, 0);
      ctx.lineTo(i, size);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, i);
      ctx.lineTo(size, i);
      ctx.stroke();
    }

    // Real-world amber calibration tape corner L-brackets
    ctx.strokeStyle = 'rgba(245, 158, 11, 0.55)';
    ctx.lineWidth = 6;
    const bx0 = 148;
    const by0 = 248;
    const bx1 = size - 148;
    const by1 = size - 156;
    const leg = 38;
    const drawCorner = (x: number, y: number, sx: number, sy: number) => {
      ctx.beginPath();
      ctx.moveTo(x + sx * leg, y);
      ctx.lineTo(x, y);
      ctx.lineTo(x, y + sy * leg);
      ctx.stroke();
    };
    drawCorner(bx0, by0, 1, 1);
    drawCorner(bx1, by0, -1, 1);
    drawCorner(bx0, by1, 1, -1);
    drawCorner(bx1, by1, -1, -1);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = maxAniso;
  tex.needsUpdate = true;
  return tex;
}

function createContactShadowTexture(): THREE.CanvasTexture {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;

  const grad = ctx.createRadialGradient(
    size / 2,
    size / 2,
    size * 0.08,
    size / 2,
    size / 2,
    size * 0.5
  );
  grad.addColorStop(0, 'rgba(0, 0, 0, 0.62)');
  grad.addColorStop(0.55, 'rgba(0, 0, 0, 0.24)');
  grad.addColorStop(1, 'rgba(0, 0, 0, 0.0)');

  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

function createFiducialFaceTexture(
  bgHex: string,
  accentHex: string,
  patternSeed: number,
  maxAniso: number
): THREE.CanvasTexture {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;

  ctx.fillStyle = bgHex;
  ctx.fillRect(0, 0, size, size);

  // Outer crisp border
  ctx.strokeStyle = accentHex;
  ctx.lineWidth = 14;
  ctx.strokeRect(14, 14, size - 28, size - 28);

  // Inner geometric fiducial marker (AprilTag-inspired 4x4 grid)
  const cell = 36;
  const start = (size - cell * 4) / 2;
  ctx.fillStyle = '#0f172a';
  ctx.fillRect(start - 10, start - 10, cell * 4 + 20, cell * 4 + 20);

  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      const bit = ((patternSeed >> ((r * 4 + c) % 12)) + r + c) % 2;
      if (bit === 1) {
        ctx.fillStyle = '#f8fafc';
        ctx.fillRect(start + c * cell + 3, start + r * cell + 3, cell - 6, cell - 6);
      }
    }
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = maxAniso;
  tex.needsUpdate = true;
  return tex;
}

export function createLabMaterials(renderer: THREE.WebGLRenderer, isSoftwareGl: boolean): LabMaterialSet {
  const maxAniso = renderer.capabilities.getMaxAnisotropy();

  const benchSimTex = createOpticalBenchTexture(false, maxAniso);
  const benchRealTex = createOpticalBenchTexture(true, maxAniso);
  const shadowTex = createContactShadowTexture();

  const texturesToDispose: THREE.Texture[] = [benchSimTex, benchRealTex, shadowTex];
  const materialsToDispose: THREE.Material[] = [];

  const track = <T extends THREE.Material>(m: T): T => {
    materialsToDispose.push(m);
    return m;
  };

  // Distinct roughness & metalness separation across adjacent PiPER assemblies
  const chassisWhite = track(
    new THREE.MeshPhysicalMaterial({
      color: 0xe6e9ef,
      roughness: 0.34,
      metalness: 0.08,
      clearcoat: 0.45,
      clearcoatRoughness: 0.24,
    })
  );

  const anodizedDark = track(
    new THREE.MeshStandardMaterial({
      color: 0x1d2330,
      roughness: 0.52,
      metalness: 0.42,
    })
  );

  const machinedAluminum = track(
    new THREE.MeshPhysicalMaterial({
      color: 0xbac4d1,
      roughness: 0.22,
      metalness: 0.88,
      anisotropy: isSoftwareGl ? 0 : 0.65,
    })
  );

  const accentCobalt = track(
    new THREE.MeshStandardMaterial({
      color: 0x2563eb,
      roughness: 0.28,
      metalness: 0.68,
    })
  );

  const accentSlate = track(
    new THREE.MeshStandardMaterial({
      color: 0x3b4559,
      roughness: 0.46,
      metalness: 0.55,
    })
  );

  const rubberGrip = track(
    new THREE.MeshStandardMaterial({
      color: 0x14171d,
      roughness: 0.88,
      metalness: 0.04,
    })
  );

  const cameraLens = track(
    new THREE.MeshPhysicalMaterial({
      color: 0x0d1b36,
      roughness: 0.08,
      metalness: 0.2,
      clearcoat: 1.0,
      clearcoatRoughness: 0.05,
    })
  );

  const gantryRail = track(
    new THREE.MeshStandardMaterial({
      color: 0x2c3442,
      roughness: 0.36,
      metalness: 0.78,
    })
  );

  const benchSimMat = track(
    new THREE.MeshStandardMaterial({
      map: benchSimTex,
      roughness: 0.68,
      metalness: 0.18,
    })
  );

  const benchRealMat = track(
    new THREE.MeshStandardMaterial({
      map: benchRealTex,
      roughness: 0.82,
      metalness: 0.08,
    })
  );

  const contactShadowMat = track(
    new THREE.MeshBasicMaterial({
      map: shadowTex,
      transparent: true,
      depthWrite: false,
      opacity: 0.55,
    })
  );

  const goalPadMat = track(
    new THREE.MeshStandardMaterial({
      color: 0x1e3a8a,
      emissive: 0x1d4ed8,
      emissiveIntensity: 0.45,
      roughness: 0.4,
      metalness: 0.3,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    })
  );

  const goalGhostMat = track(
    new THREE.MeshBasicMaterial({
      color: 0x60a5fa,
      wireframe: true,
      transparent: true,
      opacity: 0.45,
      depthWrite: false,
    })
  );

  const blockCobalt = track(
    new THREE.MeshPhysicalMaterial({
      color: 0x2563eb,
      roughness: 0.26,
      metalness: 0.25,
      clearcoat: 0.5,
      clearcoatRoughness: 0.2,
    })
  );

  const blockAmber = track(
    new THREE.MeshPhysicalMaterial({
      color: 0xd97706,
      roughness: 0.28,
      metalness: 0.22,
      clearcoat: 0.45,
      clearcoatRoughness: 0.22,
    })
  );

  const blockCeramic = track(
    new THREE.MeshPhysicalMaterial({
      color: 0xe2e8f0,
      roughness: 0.32,
      metalness: 0.12,
      clearcoat: 0.35,
      clearcoatRoughness: 0.28,
    })
  );

  const socketAluminum = track(
    new THREE.MeshPhysicalMaterial({
      color: 0x94a3b8,
      roughness: 0.28,
      metalness: 0.82,
    })
  );

  const markerBody = track(
    new THREE.MeshPhysicalMaterial({
      color: 0xf1f5f9,
      roughness: 0.26,
      metalness: 0.15,
      clearcoat: 0.6,
    })
  );

  const markerTip = track(
    new THREE.MeshStandardMaterial({
      color: 0x2563eb,
      roughness: 0.35,
      metalness: 0.35,
    })
  );

  const faceConfigs: Array<[string, string, number]> = [
    ['#e2e8f0', '#2563eb', 0b101101100101],
    ['#e2e8f0', '#d97706', 0b011011011010],
    ['#e2e8f0', '#0ea5e9', 0b110010101100],
    ['#e2e8f0', '#10b981', 0b001101011001],
    ['#e2e8f0', '#6366f1', 0b100111001011],
    ['#e2e8f0', '#f59e0b', 0b010110110110],
  ];

  const cubeMaterials = faceConfigs.map(([bg, acc, seed]) => {
    const tex = createFiducialFaceTexture(bg, acc, seed, maxAniso);
    texturesToDispose.push(tex);
    return track(
      new THREE.MeshStandardMaterial({
        map: tex,
        roughness: 0.34,
        metalness: 0.1,
      })
    );
  });

  return {
    chassisWhite,
    anodizedDark,
    machinedAluminum,
    accentCobalt,
    accentSlate,
    rubberGrip,
    cameraLens,
    gantryRail,
    benchSimMat,
    benchRealMat,
    contactShadowMat,
    goalPadMat,
    goalGhostMat,
    blockCobalt,
    blockAmber,
    blockCeramic,
    socketAluminum,
    markerBody,
    markerTip,
    cubeMaterials,
    dispose: () => {
      for (const t of texturesToDispose) t.dispose();
      for (const m of materialsToDispose) m.dispose();
    },
  };
}

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { JepaSadlEngine } from './jepaSadlEngine';
import { createHomeJoints, forwardPiperTip, solvePiperIK } from './kinematics';
import { createLabMaterials, type LabMaterialSet } from './materials';
import { PiperRobotArm } from './piperRobot';
import type {
  ArmSide,
  CameraPreset,
  CemCandidate,
  JointAngles,
  SimConfig,
  SimTelemetry,
  TaskId,
  Vec3,
} from './types';

const LEFT_BASE: Vec3 = { x: -0.29, y: 0, z: -0.22 };
const RIGHT_BASE: Vec3 = { x: 0.29, y: 0, z: -0.22 };
const LEFT_BASE_YAW = 0.24;
const RIGHT_BASE_YAW = -0.24;

const BENCH_W = 1.24;
const BENCH_D = 0.86;
const BENCH_THICK = 0.044;

const CAMERA_PRESETS: Record<CameraPreset, { pos: Vec3; target: Vec3 }> = {
  overview: { pos: { x: 0.0, y: 0.72, z: 0.96 }, target: { x: 0.0, y: 0.14, z: 0.02 } },
  'front-bench': { pos: { x: 0.42, y: 0.46, z: 0.78 }, target: { x: 0.0, y: 0.12, z: 0.06 } },
  closeup: { pos: { x: -0.22, y: 0.34, z: 0.46 }, target: { x: 0.0, y: 0.1, z: 0.11 } },
  overhead: { pos: { x: 0.0, y: 1.05, z: 0.22 }, target: { x: 0.0, y: 0.04, z: 0.06 } },
};

interface DynamicProp {
  mesh: THREE.Object3D;
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  yaw: number;
  halfHeight: number;
  heldBy: ArmSide | null;
  stackedIndex: number; // -1 if not stacked
}

type TaskPhase =
  | 'approach-pick'
  | 'descend-pick'
  | 'close-grip'
  | 'lift-carry'
  | 'handover-reach'
  | 'handover-transfer'
  | 'align-goal'
  | 'descend-place'
  | 'release'
  | 'retreat'
  | 'cycle-complete';

export class WorkbenchScene {
  private readonly container: HTMLElement;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly controls: OrbitControls;
  private readonly isSoftwareGl: boolean;
  private readonly mats: LabMaterialSet;
  private readonly engine: JepaSadlEngine;

  // Lighting & environment
  private readonly keyLight: THREE.DirectionalLight;
  private readonly hemiLight: THREE.HemisphereLight;
  private readonly rimLight: THREE.DirectionalLight;
  private readonly benchTopMesh: THREE.Mesh;
  private readonly gantryGroup: THREE.Group;
  private readonly frustumLines: THREE.LineSegments;
  private readonly overheadCamera: THREE.PerspectiveCamera;

  // Offscreen 3-camera sensor capture (zero extra WebGL contexts)
  private readonly sensorWidth = 160;
  private readonly sensorHeight = 100;
  private readonly sensorTarget: THREE.WebGLRenderTarget;
  private readonly sensorReadBuf: Uint8Array;
  private readonly sensorImageData: ImageData;
  private readonly sRgbLut: Uint8ClampedArray;
  private sensorCtxs: {
    overhead: CanvasRenderingContext2D | null;
    leftWrist: CanvasRenderingContext2D | null;
    rightWrist: CanvasRenderingContext2D | null;
  } = { overhead: null, leftWrist: null, rightWrist: null };
  private lastSensorCaptureMs = 0;

  // Dual PiPER Arms
  private readonly leftArm: PiperRobotArm;
  private readonly rightArm: PiperRobotArm;
  private leftJoints: JointAngles = createHomeJoints();
  private rightJoints: JointAngles = createHomeJoints();

  // Task Props & Visual Aids
  private readonly propsGroup = new THREE.Group();
  private readonly goalPadGroup = new THREE.Group();
  private readonly goalGhostMesh: THREE.Mesh;
  private readonly socketGroup = new THREE.Group();
  private readonly markerCradleGroup = new THREE.Group();
  private blocks: DynamicProp[] = [];
  private markerProp!: DynamicProp;
  private cubeProp!: DynamicProp;

  // Action Chunk & CEM Trajectory Visuals (pooled, zero-GC in loop)
  private readonly actionLine: THREE.Line;
  private readonly actionLinePositions: Float32Array;
  private readonly actionDotMeshes: THREE.Mesh[] = [];
  private readonly cemLines: THREE.Line[] = [];
  private readonly cemLineBuffers: Float32Array[] = [];
  private readonly cemNormalMat: THREE.LineBasicMaterial;
  private readonly cemEliteMat: THREE.LineBasicMaterial;
  private readonly actionLineMat: THREE.LineBasicMaterial;

  // Goal & Task State Machine
  private goalPos: Vec3 = { x: 0.0, y: 0, z: 0.12 };
  private goalYaw = Math.PI / 2;
  private activeBlockIdx = 0;
  private activeArm: ArmSide = 'left';
  private phase: TaskPhase = 'approach-pick';
  private phaseTimer = 0;
  private simTime = 0;
  private cycleCount = 0;
  private successCount = 0;
  private attemptCount = 0;
  private disturbanceTimer = 0;
  private collapsedMissLatch = false;

  // Smooth Camera Preset Transition
  private camAnimActive = false;
  private camTargetPos = new THREE.Vector3();
  private camTargetLook = new THREE.Vector3();

  // Reusable scratch objects (zero-GC)
  private readonly _raycaster = new THREE.Raycaster();
  private readonly _pointer = new THREE.Vector2();
  private readonly _v3a = new THREE.Vector3();
  private readonly _v3b = new THREE.Vector3();
  private readonly _plane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);

  // Config & Telemetry callback
  private config: SimConfig;
  private readonly onTelemetry: (t: SimTelemetry) => void;
  private readonly onGoalMoved?: (pos: Vec3) => void;
  private lastTelemetryPush = 0;

  // Loop & lifecycle
  private frameId = 0;
  private lastFrameTs = 0;
  private disposed = false;
  private contextLost = false;
  private pointerDownPos = { x: 0, y: 0 };
  private readonly extraGeometries: THREE.BufferGeometry[] = [];
  private readonly extraMaterials: THREE.Material[] = [];
  private envTex: THREE.Texture | null = null;

  constructor(
    container: HTMLElement,
    initialConfig: SimConfig,
    onTelemetry: (t: SimTelemetry) => void,
    onGoalMoved?: (pos: Vec3) => void
  ) {
    this.container = container;
    this.config = { ...initialConfig };
    this.onTelemetry = onTelemetry;
    this.onGoalMoved = onGoalMoved;
    this.engine = new JepaSadlEngine();

    // Detect software WebGL strictly from GPU renderer string
    this.isSoftwareGl = (() => {
      const probe = document.createElement('canvas').getContext('webgl2');
      if (!probe) return true;
      const ext = probe.getExtension('WEBGL_debug_renderer_info');
      const param = ext ? ext.UNMASKED_RENDERER_WEBGL : probe.RENDERER;
      const gpu = String(probe.getParameter(param));
      probe.getExtension('WEBGL_lose_context')?.loseContext();
      return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
    })();

    // Renderer
    this.renderer = new THREE.WebGLRenderer({
      antialias: !this.isSoftwareGl,
      powerPreference: 'high-performance',
    });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    this.renderer.setPixelRatio(
      this.isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2)
    );
    this.renderer.shadowMap.enabled = !this.isSoftwareGl;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.setSize(container.clientWidth || window.innerWidth, container.clientHeight || window.innerHeight);
    container.appendChild(this.renderer.domElement);

    // Scene & Horizon Fog
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0b0e14);
    this.scene.fog = new THREE.FogExp2(0x0b0e14, 0.24);

    // Studio Environment Reflection (RoomEnvironment on every device)
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environment = this.envTex;
    pmrem.dispose();

    // Camera
    const aspect = (container.clientWidth || window.innerWidth) / (container.clientHeight || window.innerHeight);
    this.camera = new THREE.PerspectiveCamera(42, aspect, 0.04, 24);
    const p0 = CAMERA_PRESETS.overview;
    this.camera.position.set(p0.pos.x, p0.pos.y, p0.pos.z);

    // OrbitControls
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(p0.target.x, p0.target.y, p0.target.z);
    this.controls.enableDamping = !this.isSoftwareGl;
    this.controls.dampingFactor = 0.06;
    this.controls.minDistance = 0.35;
    this.controls.maxDistance = 2.4;
    this.controls.maxPolarAngle = Math.PI * 0.48;
    this.controls.minPolarAngle = 0.08;
    this.controls.addEventListener('start', () => {
      this.camAnimActive = false;
    });
    this.controls.update();

    // 3-Point Warm/Cool Studio Lighting Rig
    this.hemiLight = new THREE.HemisphereLight(0xcbd5e1, 0x1e2533, 0.72);
    this.scene.add(this.hemiLight);

    this.keyLight = new THREE.DirectionalLight(0xfff4e6, 2.05);
    this.keyLight.position.set(1.4, 2.3, 1.35);
    this.keyLight.castShadow = !this.isSoftwareGl;
    this.keyLight.shadow.mapSize.set(1024, 1024);
    this.keyLight.shadow.camera.near = 0.4;
    this.keyLight.shadow.camera.far = 6.0;
    this.keyLight.shadow.camera.left = -0.95;
    this.keyLight.shadow.camera.right = 0.95;
    this.keyLight.shadow.camera.top = 0.95;
    this.keyLight.shadow.camera.bottom = -0.95;
    this.keyLight.shadow.bias = -0.0005;
    this.keyLight.shadow.normalBias = 0.015;
    this.scene.add(this.keyLight);

    this.rimLight = new THREE.DirectionalLight(0x93c5fd, 0.85);
    this.rimLight.position.set(-1.6, 1.4, -1.2);
    this.scene.add(this.rimLight);

    // Materials
    this.mats = createLabMaterials(this.renderer, this.isSoftwareGl);

    // Build Lab Floor, Optical Workbench & Overhead Stereo Gantry
    this.benchTopMesh = this.buildWorkbench();
    const { gantry, frustum, overheadCam } = this.buildOverheadGantry();
    this.gantryGroup = gantry;
    this.frustumLines = frustum;
    this.overheadCamera = overheadCam;
    this.scene.add(this.gantryGroup);

    // Initialize shared offscreen render target & linear->sRGB LUT for the 3-camera input feeds
    this.sensorTarget = new THREE.WebGLRenderTarget(this.sensorWidth, this.sensorHeight, {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      type: THREE.UnsignedByteType,
      depthBuffer: true,
    });
    this.sensorReadBuf = new Uint8Array(this.sensorWidth * this.sensorHeight * 4);
    this.sensorImageData = new ImageData(this.sensorWidth, this.sensorHeight);
    this.sRgbLut = new Uint8ClampedArray(256);
    for (let i = 0; i < 256; i++) {
      // Mild exposure boost + sRGB gamma curve so linear WebGLRenderTarget matches main view
      const lin = Math.min(1, (i / 255) * 1.15);
      const srgb = lin <= 0.0031308 ? lin * 12.92 : 1.055 * Math.pow(lin, 1 / 2.4) - 0.055;
      this.sRgbLut[i] = Math.round(Math.max(0, Math.min(1, srgb)) * 255);
    }

    // Build Dual AgileX PiPER Robotic Arms
    this.leftArm = new PiperRobotArm(this.mats, this.mats.accentCobalt);
    this.leftArm.root.position.set(LEFT_BASE.x, LEFT_BASE.y, LEFT_BASE.z);
    this.leftArm.root.rotation.y = LEFT_BASE_YAW;
    this.scene.add(this.leftArm.root);

    this.rightArm = new PiperRobotArm(this.mats, this.mats.accentSlate);
    this.rightArm.root.position.set(RIGHT_BASE.x, RIGHT_BASE.y, RIGHT_BASE.z);
    this.rightArm.root.rotation.y = RIGHT_BASE_YAW;
    this.scene.add(this.rightArm.root);

    // Build Goal Pad & Visual Intent Ghost
    this.goalGhostMesh = this.buildGoalPadAndGhost();
    this.scene.add(this.goalPadGroup);
    this.scene.add(this.propsGroup);

    // Build Pooled Trajectory Visuals (INTACT Action Chunk + CEM Rollout Fan)
    this.actionLineMat = new THREE.LineBasicMaterial({
      color: 0x3b82f6,
      transparent: true,
      opacity: 0.92,
    });
    this.extraMaterials.push(this.actionLineMat);

    this.actionLinePositions = new Float32Array(9 * 3);
    const actionGeo = new THREE.BufferGeometry();
    actionGeo.setAttribute('position', new THREE.BufferAttribute(this.actionLinePositions, 3));
    this.extraGeometries.push(actionGeo);
    this.actionLine = new THREE.Line(actionGeo, this.actionLineMat);
    this.actionLine.frustumCulled = false;
    this.scene.add(this.actionLine);

    const dotGeo = new THREE.SphereGeometry(0.0052, 10, 10);
    const dotMat = new THREE.MeshBasicMaterial({ color: 0x93c5fd });
    this.extraGeometries.push(dotGeo);
    this.extraMaterials.push(dotMat);
    for (let i = 0; i < 8; i++) {
      const m = new THREE.Mesh(dotGeo, dotMat);
      this.actionDotMeshes.push(m);
      this.scene.add(m);
    }

    this.cemNormalMat = new THREE.LineBasicMaterial({
      color: 0xf59e0b,
      transparent: true,
      opacity: 0.24,
    });
    this.cemEliteMat = new THREE.LineBasicMaterial({
      color: 0xfef08a,
      transparent: true,
      opacity: 0.88,
    });
    this.extraMaterials.push(this.cemNormalMat, this.cemEliteMat);

    for (let c = 0; c < 24; c++) {
      const buf = new Float32Array(9 * 3);
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(buf, 3));
      this.extraGeometries.push(geo);
      const line = new THREE.Line(geo, this.cemNormalMat);
      line.visible = false;
      line.frustumCulled = false;
      this.cemLineBuffers.push(buf);
      this.cemLines.push(line);
      this.scene.add(line);
    }

    // Initialize Task Props & Domain Styling
    this.buildTaskProps();
    this.applyDomainAppearance(this.config.domainMode);
    this.setupTask(this.config.taskId);

    // Event listeners
    window.addEventListener('resize', this.handleResize);
    this.renderer.domElement.addEventListener('pointerdown', this.handlePointerDown);
    this.renderer.domElement.addEventListener('pointerup', this.handlePointerUp);
    this.renderer.domElement.addEventListener('webglcontextlost', this.handleContextLost);
    this.renderer.domElement.addEventListener('webglcontextrestored', this.handleContextRestored);

    if (!this.isSoftwareGl) {
      this.renderer.compile(this.scene, this.camera);
    }

    // Start loop
    this.lastFrameTs = performance.now();
    this.scheduleNextFrame();
  }

  private trackGeo<T extends THREE.BufferGeometry>(g: T): T {
    this.extraGeometries.push(g);
    return g;
  }

  private trackMat<T extends THREE.Material>(m: T): T {
    this.extraMaterials.push(m);
    return m;
  }

  private buildWorkbench(): THREE.Mesh {
    const group = new THREE.Group();

    // Extended studio floor plane so the workbench rests naturally inside the lab space
    const floorMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: 0x0d1118,
        roughness: 0.9,
        metalness: 0.08,
      })
    );
    const floor = new THREE.Mesh(this.trackGeo(new THREE.PlaneGeometry(18, 18)), floorMat);
    floor.rotation.x = -Math.PI / 2;
    floor.position.y = -0.52;
    floor.receiveShadow = true;
    group.add(floor);

    // Top optical breadboard slab (top surface strictly at y = 0)
    const sideMat = this.mats.anodizedDark;
    const topMaterials = [
      sideMat,
      sideMat,
      this.mats.benchSimMat,
      sideMat,
      sideMat,
      sideMat,
    ];
    const benchTop = new THREE.Mesh(
      this.trackGeo(new THREE.BoxGeometry(BENCH_W, BENCH_THICK, BENCH_D)),
      topMaterials
    );
    benchTop.position.set(0, -BENCH_THICK / 2, 0.02);
    benchTop.receiveShadow = true;
    benchTop.castShadow = true;
    group.add(benchTop);

    // Brushed aluminum perimeter trim rails around workbench edge
    const railH = 0.016;
    const frontRail = new THREE.Mesh(
      this.trackGeo(new THREE.BoxGeometry(BENCH_W + 0.012, railH, 0.012)),
      this.mats.machinedAluminum
    );
    frontRail.position.set(0, -0.012, 0.02 + BENCH_D / 2 + 0.004);
    const backRail = frontRail.clone();
    backRail.position.z = 0.02 - BENCH_D / 2 - 0.004;
    group.add(frontRail, backRail);

    // 4 industrial extruded aluminum table legs + cross-bars
    const legGeo = this.trackGeo(new THREE.BoxGeometry(0.052, 0.48, 0.052));
    const legCoords: Array<[number, number]> = [
      [-BENCH_W / 2 + 0.08, -BENCH_D / 2 + 0.1],
      [BENCH_W / 2 - 0.08, -BENCH_D / 2 + 0.1],
      [-BENCH_W / 2 + 0.08, BENCH_D / 2 - 0.06],
      [BENCH_W / 2 - 0.08, BENCH_D / 2 - 0.06],
    ];
    for (const [lx, lz] of legCoords) {
      const leg = new THREE.Mesh(legGeo, this.mats.gantryRail);
      leg.position.set(lx, -0.28, lz);
      leg.castShadow = true;
      group.add(leg);
    }

    // Under-bench cross stretcher beam
    const stretcher = new THREE.Mesh(
      this.trackGeo(new THREE.BoxGeometry(BENCH_W - 0.2, 0.036, 0.036)),
      this.mats.gantryRail
    );
    stretcher.position.set(0, -0.34, -0.26);
    group.add(stretcher);

    this.scene.add(group);
    return benchTop;
  }

  private buildOverheadGantry(): {
    gantry: THREE.Group;
    frustum: THREE.LineSegments;
    overheadCam: THREE.PerspectiveCamera;
  } {
    const gantry = new THREE.Group();
    const postH = 0.68;
    const postZ = -0.34;
    const postX = 0.56;

    // Two vertical 4040 aluminum extrusion uprights mounted to the rear edge
    const uprightGeo = this.trackGeo(new THREE.BoxGeometry(0.034, postH, 0.034));
    const leftPost = new THREE.Mesh(uprightGeo, this.mats.gantryRail);
    leftPost.position.set(-postX, postH / 2, postZ);
    leftPost.castShadow = true;

    const rightPost = new THREE.Mesh(uprightGeo, this.mats.gantryRail);
    rightPost.position.set(postX, postH / 2, postZ);
    rightPost.castShadow = true;

    // Corner gusset brackets
    const gussetGeo = this.trackGeo(new THREE.BoxGeometry(0.06, 0.06, 0.044));
    const gL = new THREE.Mesh(gussetGeo, this.mats.anodizedDark);
    gL.position.set(-postX, 0.03, postZ);
    const gR = new THREE.Mesh(gussetGeo, this.mats.anodizedDark);
    gR.position.set(postX, 0.03, postZ);

    // Top crossbeam
    const crossBeam = new THREE.Mesh(
      this.trackGeo(new THREE.BoxGeometry(postX * 2 + 0.06, 0.034, 0.034)),
      this.mats.gantryRail
    );
    crossBeam.position.set(0, postH, postZ);
    crossBeam.castShadow = true;

    // Forward cantilevered overhead RGB-D camera boom
    const boomLen = 0.44;
    const camBoom = new THREE.Mesh(
      this.trackGeo(new THREE.BoxGeometry(0.026, 0.026, boomLen)),
      this.mats.machinedAluminum
    );
    camBoom.position.set(0, postH, postZ + boomLen / 2);

    // Stereo RGB-D Overhead Sensor Bar (RealSense-style dual-lens bar)
    const camPos = new THREE.Vector3(0, postH - 0.024, postZ + boomLen);
    const camBar = new THREE.Mesh(
      this.trackGeo(new THREE.BoxGeometry(0.115, 0.024, 0.028)),
      this.mats.anodizedDark
    );
    camBar.position.copy(camPos);
    camBar.rotation.x = 0.25;

    const lensGeo = this.trackGeo(new THREE.CylinderGeometry(0.0065, 0.0065, 0.006, 14));
    const lens1 = new THREE.Mesh(lensGeo, this.mats.cameraLens);
    lens1.position.set(-0.032, camPos.y - 0.012, camPos.z + 0.004);
    const lens2 = new THREE.Mesh(lensGeo, this.mats.cameraLens);
    lens2.position.set(0.032, camPos.y - 0.012, camPos.z + 0.004);
    const lensMid = new THREE.Mesh(lensGeo, this.mats.accentCobalt);
    lensMid.position.set(0, camPos.y - 0.012, camPos.z + 0.004);

    gantry.add(leftPost, rightPost, gL, gR, crossBeam, camBoom, camBar, lens1, lens2, lensMid);

    // Subtle overhead stereo camera frustum rays to workspace corners
    const corners = [
      new THREE.Vector3(-0.32, 0.004, -0.06),
      new THREE.Vector3(0.32, 0.004, -0.06),
      new THREE.Vector3(0.32, 0.004, 0.28),
      new THREE.Vector3(-0.32, 0.004, 0.28),
    ];
    const verts: number[] = [];
    for (let i = 0; i < 4; i++) {
      verts.push(camPos.x, camPos.y - 0.012, camPos.z, corners[i].x, corners[i].y, corners[i].z);
      const next = corners[(i + 1) % 4];
      verts.push(corners[i].x, corners[i].y, corners[i].z, next.x, next.y, next.z);
    }
    const frustumGeo = this.trackGeo(new THREE.BufferGeometry());
    frustumGeo.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
    const frustumMat = this.trackMat(
      new THREE.LineBasicMaterial({
        color: 0x60a5fa,
        transparent: true,
        opacity: 0.2,
      })
    );
    const frustum = new THREE.LineSegments(frustumGeo, frustumMat);
    gantry.add(frustum);

    // Real overhead RGB-D camera positioned at the gantry stereo bar center lens
    const overheadCam = new THREE.PerspectiveCamera(50, 160 / 100, 0.05, 5.0);
    overheadCam.position.set(camPos.x, camPos.y - 0.02, camPos.z);
    overheadCam.up.set(0, 0, -1);
    overheadCam.lookAt(0, 0.0, 0.11);
    gantry.add(overheadCam);

    return { gantry, frustum, overheadCam };
  }

  private buildGoalPadAndGhost(): THREE.Mesh {
    // Low-profile illuminated goal target reticle flush on optical bench
    const ringGeo = this.trackGeo(new THREE.RingGeometry(0.044, 0.052, 32));
    const ring = new THREE.Mesh(ringGeo, this.mats.goalPadMat);
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = 0.0025;
    this.goalPadGroup.add(ring);

    const innerPad = new THREE.Mesh(
      this.trackGeo(new THREE.CircleGeometry(0.036, 32)),
      this.trackMat(
        new THREE.MeshBasicMaterial({
          color: 0x2563eb,
          transparent: true,
          opacity: 0.14,
          depthWrite: false,
        })
      )
    );
    innerPad.rotation.x = -Math.PI / 2;
    innerPad.position.y = 0.002;
    this.goalPadGroup.add(innerPad);

    // Translucent wireframe ghost showing visual goal intent z_g
    const ghostMesh = new THREE.Mesh(
      this.trackGeo(new THREE.BoxGeometry(0.048, 0.048, 0.048)),
      this.mats.goalGhostMat
    );
    ghostMesh.position.y = 0.024;
    this.goalPadGroup.add(ghostMesh);

    return ghostMesh;
  }

  private buildTaskProps(): void {
    // --- Task 1: Three precision anodized stacking blocks ---
    const blockSize = 0.046;
    const blockGeo = this.trackGeo(new THREE.BoxGeometry(blockSize, blockSize, blockSize));
    const blockMats = [this.mats.blockCobalt, this.mats.blockAmber, this.mats.blockCeramic];

    this.blocks = blockMats.map((mat) => {
      const grp = new THREE.Group();
      const body = new THREE.Mesh(blockGeo, mat);
      body.castShadow = true;
      body.receiveShadow = true;
      grp.add(body);

      // Machined top alignment bezel on each block
      const bezel = new THREE.Mesh(
        this.trackGeo(new THREE.BoxGeometry(blockSize * 0.68, 0.004, blockSize * 0.68)),
        this.mats.anodizedDark
      );
      bezel.position.y = blockSize / 2 + 0.001;
      grp.add(bezel);

      // Ground contact shadow
      const sh = new THREE.Mesh(
        this.trackGeo(new THREE.PlaneGeometry(0.085, 0.085)),
        this.mats.contactShadowMat
      );
      sh.rotation.x = -Math.PI / 2;
      sh.position.y = -blockSize / 2 + 0.0015;
      grp.add(sh);

      this.propsGroup.add(grp);
      return {
        mesh: grp,
        pos: new THREE.Vector3(),
        vel: new THREE.Vector3(),
        yaw: 0,
        halfHeight: blockSize / 2,
        heldBy: null,
        stackedIndex: -1,
      };
    });

    // --- Task 2: Precision Marker & Machined Socket Block ---
    const markerGrp = new THREE.Group();
    const barrel = new THREE.Mesh(
      this.trackGeo(new THREE.CylinderGeometry(0.013, 0.013, 0.082, 20)),
      this.mats.markerBody
    );
    barrel.position.y = 0.008;
    barrel.castShadow = true;
    const tip = new THREE.Mesh(
      this.trackGeo(new THREE.CylinderGeometry(0.0085, 0.0125, 0.024, 16)),
      this.mats.markerTip
    );
    tip.position.y = -0.042;
    const capRing = new THREE.Mesh(
      this.trackGeo(new THREE.CylinderGeometry(0.0136, 0.0136, 0.012, 20)),
      this.mats.anodizedDark
    );
    capRing.position.y = 0.044;
    markerGrp.add(barrel, tip, capRing);
    this.propsGroup.add(markerGrp);

    this.markerProp = {
      mesh: markerGrp,
      pos: new THREE.Vector3(),
      vel: new THREE.Vector3(),
      yaw: 0,
      halfHeight: 0.054,
      heldBy: null,
      stackedIndex: -1,
    };

    // Marker cradle stand (resting tray)
    const cradleBase = new THREE.Mesh(
      this.trackGeo(new THREE.CylinderGeometry(0.032, 0.036, 0.014, 24)),
      this.mats.anodizedDark
    );
    cradleBase.position.y = 0.007;
    cradleBase.receiveShadow = true;
    const cradleLip = new THREE.Mesh(
      this.trackGeo(new THREE.TorusGeometry(0.019, 0.004, 10, 24)),
      this.mats.machinedAluminum
    );
    cradleLip.rotation.x = Math.PI / 2;
    cradleLip.position.y = 0.015;
    this.markerCradleGroup.add(cradleBase, cradleLip);
    this.markerCradleGroup.position.set(0.18, 0, 0.09);
    this.propsGroup.add(this.markerCradleGroup);

    // Machined aluminum insertion socket block (moves with Goal Pad in marker-insert task)
    const sockBody = new THREE.Mesh(
      this.trackGeo(new THREE.BoxGeometry(0.074, 0.054, 0.074)),
      this.mats.socketAluminum
    );
    sockBody.position.y = 0.027;
    sockBody.castShadow = true;
    sockBody.receiveShadow = true;
    const sockBore = new THREE.Mesh(
      this.trackGeo(new THREE.CylinderGeometry(0.0165, 0.0165, 0.004, 24)),
      this.mats.rubberGrip
    );
    sockBore.position.y = 0.0545;
    const sockChamfer = new THREE.Mesh(
      this.trackGeo(new THREE.TorusGeometry(0.0175, 0.003, 10, 24)),
      this.mats.accentCobalt
    );
    sockChamfer.rotation.x = Math.PI / 2;
    sockChamfer.position.y = 0.055;
    this.socketGroup.add(sockBody, sockBore, sockChamfer);
    this.propsGroup.add(this.socketGroup);

    // --- Task 3: Bimanual Fiducial Calibration Cube ---
    const cubeSize = 0.054;
    const cubeMesh = new THREE.Mesh(
      this.trackGeo(new THREE.BoxGeometry(cubeSize, cubeSize, cubeSize)),
      this.mats.cubeMaterials
    );
    cubeMesh.castShadow = true;
    cubeMesh.receiveShadow = true;
    const cubeGrp = new THREE.Group();
    cubeGrp.add(cubeMesh);
    this.propsGroup.add(cubeGrp);

    this.cubeProp = {
      mesh: cubeGrp,
      pos: new THREE.Vector3(),
      vel: new THREE.Vector3(),
      yaw: 0,
      halfHeight: cubeSize / 2,
      heldBy: null,
      stackedIndex: -1,
    };
  }

  public setupTask(taskId: TaskId): void {
    this.config.taskId = taskId;
    this.engine.reset();
    this.phase = 'approach-pick';
    this.phaseTimer = 0;
    this.activeBlockIdx = 0;
    this.collapsedMissLatch = false;
    this.disturbanceTimer = 0;

    // Toggle prop visibility cleanly per task
    for (const b of this.blocks) {
      b.mesh.visible = taskId === 'block-stack';
      b.heldBy = null;
      b.stackedIndex = -1;
      b.vel.set(0, 0, 0);
    }
    this.markerProp.mesh.visible = taskId === 'marker-insert';
    this.markerProp.heldBy = null;
    this.markerProp.vel.set(0, 0, 0);
    this.markerCradleGroup.visible = taskId === 'marker-insert';
    this.socketGroup.visible = taskId === 'marker-insert';

    this.cubeProp.mesh.visible = taskId === 'bimanual-cube';
    this.cubeProp.heldBy = null;
    this.cubeProp.vel.set(0, 0, 0);

    if (taskId === 'block-stack') {
      this.goalPos = { x: 0.0, y: 0, z: 0.13 };
      this.goalYaw = 0;
      this.blocks[0].pos.set(-0.18, this.blocks[0].halfHeight, 0.08);
      this.blocks[1].pos.set(0.18, this.blocks[1].halfHeight, 0.09);
      this.blocks[2].pos.set(-0.16, this.blocks[2].halfHeight, 0.19);
      this.blocks.forEach((b, idx) => {
        b.yaw = idx === 1 ? 0.25 : -0.18;
        b.mesh.position.copy(b.pos);
        b.mesh.rotation.set(0, b.yaw, 0);
      });
      this.activeArm = 'left';
      this.goalGhostMesh.scale.set(1, 1, 1);
    } else if (taskId === 'marker-insert') {
      this.goalPos = { x: -0.05, y: 0, z: 0.13 };
      this.goalYaw = 0;
      this.markerProp.pos.set(0.18, this.markerProp.halfHeight + 0.012, 0.09);
      this.markerProp.yaw = 0;
      this.markerProp.mesh.position.copy(this.markerProp.pos);
      this.markerProp.mesh.rotation.set(0, 0, 0);
      this.activeArm = 'right';
      this.goalGhostMesh.scale.set(0.55, 1.9, 0.55);
    } else {
      // bimanual-cube
      this.goalPos = { x: 0.16, y: 0, z: 0.13 };
      this.goalYaw = Math.PI / 2;
      this.cubeProp.pos.set(-0.18, this.cubeProp.halfHeight, 0.11);
      this.cubeProp.yaw = 0;
      this.cubeProp.mesh.position.copy(this.cubeProp.pos);
      this.cubeProp.mesh.rotation.set(0, 0, 0);
      this.activeArm = 'left';
      this.goalGhostMesh.scale.set(1.12, 1.12, 1.12);
    }

    this.syncGoalVisuals();
  }

  private syncGoalVisuals(): void {
    this.goalPadGroup.position.set(this.goalPos.x, 0, this.goalPos.z);
    if (this.config.taskId === 'block-stack') {
      const stackY = this.activeBlockIdx * 0.046 + 0.023;
      this.goalGhostMesh.position.set(0, stackY, 0);
      this.goalGhostMesh.rotation.set(0, this.goalYaw, 0);
    } else if (this.config.taskId === 'marker-insert') {
      this.socketGroup.position.set(this.goalPos.x, 0, this.goalPos.z);
      this.goalGhostMesh.position.set(0, 0.095, 0);
      this.goalGhostMesh.rotation.set(0, 0, 0);
    } else {
      this.goalGhostMesh.position.set(0, 0.027, 0);
      this.goalGhostMesh.rotation.set(0, this.goalYaw, 0);
    }
    this.goalGhostMesh.visible = this.config.showGoalGhost;
  }

  public updateConfig(next: SimConfig): void {
    const taskChanged = next.taskId !== this.config.taskId;
    const domainChanged = next.domainMode !== this.config.domainMode;
    this.config = { ...next };

    if (domainChanged) {
      this.applyDomainAppearance(next.domainMode);
    }
    if (taskChanged) {
      this.setupTask(next.taskId);
    }
    this.goalGhostMesh.visible = next.showGoalGhost;
    this.frustumLines.visible = next.showCameraFrustum;
    this.leftArm.wristFrustum.visible = next.showCameraFrustum;
    this.rightArm.wristFrustum.visible = next.showCameraFrustum;
  }

  public setSensorCanvases(
    overhead: HTMLCanvasElement | null,
    leftWrist: HTMLCanvasElement | null,
    rightWrist: HTMLCanvasElement | null
  ): void {
    this.sensorCtxs = {
      overhead: overhead ? overhead.getContext('2d') : null,
      leftWrist: leftWrist ? leftWrist.getContext('2d') : null,
      rightWrist: rightWrist ? rightWrist.getContext('2d') : null,
    };
  }

  private captureSensorFeed(
    camera: THREE.PerspectiveCamera,
    ctx: CanvasRenderingContext2D | null
  ): void {
    if (!ctx) return;
    const prevTarget = this.renderer.getRenderTarget();
    this.renderer.setRenderTarget(this.sensorTarget);
    this.renderer.clear();
    this.renderer.render(this.scene, camera);
    this.renderer.readRenderTargetPixels(
      this.sensorTarget,
      0,
      0,
      this.sensorWidth,
      this.sensorHeight,
      this.sensorReadBuf
    );
    this.renderer.setRenderTarget(prevTarget);

    // Flip Y and apply linear -> sRGB LUT into reusable ImageData buffer
    const w = this.sensorWidth;
    const h = this.sensorHeight;
    const src = this.sensorReadBuf;
    const dst = this.sensorImageData.data;
    const lut = this.sRgbLut;

    for (let y = 0; y < h; y++) {
      const srcRow = (h - 1 - y) * w * 4;
      const dstRow = y * w * 4;
      for (let x = 0; x < w * 4; x += 4) {
        dst[dstRow + x] = lut[src[srcRow + x]];
        dst[dstRow + x + 1] = lut[src[srcRow + x + 1]];
        dst[dstRow + x + 2] = lut[src[srcRow + x + 2]];
        dst[dstRow + x + 3] = 255;
      }
    }
    ctx.putImageData(this.sensorImageData, 0, 0);
  }

  private renderAllSensorFeeds(nowMs: number): void {
    if (!this.config.showCameraFeeds || this.contextLost) return;
    const hasAny =
      this.sensorCtxs.overhead || this.sensorCtxs.leftWrist || this.sensorCtxs.rightWrist;
    if (!hasAny) return;

    // Throttle to ~15 Hz on GPU so main viewport stays silky-smooth
    const minInterval = this.isSoftwareGl ? 60 : 66;
    if (nowMs - this.lastSensorCaptureMs < minInterval) return;
    this.lastSensorCaptureMs = nowMs;

    // Temporarily hide debug overlays so the 3 cameras capture raw RGB observations
    const prevActionVis = this.actionLine.visible;
    const prevFrustumVis = this.frustumLines.visible;
    const prevGhostVis = this.goalGhostMesh.visible;
    const prevLeftFrust = this.leftArm.wristFrustum.visible;
    const prevRightFrust = this.rightArm.wristFrustum.visible;

    this.actionLine.visible = false;
    this.frustumLines.visible = false;
    this.goalGhostMesh.visible = false;
    this.leftArm.wristFrustum.visible = false;
    this.rightArm.wristFrustum.visible = false;
    const prevDotVis = this.actionDotMeshes.map((d) => d.visible);
    for (const d of this.actionDotMeshes) d.visible = false;
    const prevCemVis = this.cemLines.map((l) => l.visible);
    for (const l of this.cemLines) l.visible = false;

    this.leftArm.root.updateMatrixWorld(true);
    this.rightArm.root.updateMatrixWorld(true);
    this.gantryGroup.updateMatrixWorld(true);

    this.captureSensorFeed(this.overheadCamera, this.sensorCtxs.overhead);
    this.captureSensorFeed(this.leftArm.wristCamera, this.sensorCtxs.leftWrist);
    this.captureSensorFeed(this.rightArm.wristCamera, this.sensorCtxs.rightWrist);

    // Restore visual overlays for main 3D viewport
    this.actionLine.visible = prevActionVis;
    this.frustumLines.visible = prevFrustumVis;
    this.goalGhostMesh.visible = prevGhostVis;
    this.leftArm.wristFrustum.visible = prevLeftFrust;
    this.rightArm.wristFrustum.visible = prevRightFrust;
    for (let i = 0; i < this.actionDotMeshes.length; i++) {
      this.actionDotMeshes[i].visible = prevDotVis[i];
    }
    for (let i = 0; i < this.cemLines.length; i++) {
      this.cemLines[i].visible = prevCemVis[i];
    }
  }

  private applyDomainAppearance(mode: 'sim' | 'real-zero-shot'): void {
    const matArr = this.benchTopMesh.material as THREE.Material[];
    matArr[2] = mode === 'sim' ? this.mats.benchSimMat : this.mats.benchRealMat;

    if (mode === 'sim') {
      this.keyLight.color.setHex(0xfff4e6);
      this.keyLight.intensity = 2.05;
      this.hemiLight.intensity = 0.72;
      this.scene.background = new THREE.Color(0x0b0e14);
      (this.scene.fog as THREE.FogExp2).color.setHex(0x0b0e14);
    } else {
      // Zero-shot real-world warm lab tungsten + ambient shift
      this.keyLight.color.setHex(0xffdfc2);
      this.keyLight.intensity = 2.25;
      this.hemiLight.intensity = 0.88;
      this.scene.background = new THREE.Color(0x111318);
      (this.scene.fog as THREE.FogExp2).color.setHex(0x111318);
    }
  }

  public setCameraPreset(preset: CameraPreset): void {
    const cfg = CAMERA_PRESETS[preset];
    this.camTargetPos.set(cfg.pos.x, cfg.pos.y, cfg.pos.z);
    this.camTargetLook.set(cfg.target.x, cfg.target.y, cfg.target.z);
    this.camAnimActive = true;
  }

  public resetEpisode(): void {
    this.setupTask(this.config.taskId);
  }

  /**
   * Injects a physical disturbance impulse onto the active manipulation object
   * so users can watch INTACT-Zero recover closed-loop in real time.
   */
  public triggerDisturbance(): void {
    const prop = this.getActiveProp();
    if (!prop) return;

    this.disturbanceTimer = 1.6;
    // Release if currently held so it visibly slips/knocks onto the bench
    if (prop.heldBy !== null) {
      prop.heldBy = null;
      this.phase = 'approach-pick';
      this.phaseTimer = 0;
    }

    const dirX = prop.pos.x > 0 ? -1 : 1;
    prop.vel.set(dirX * (0.28 + Math.random() * 0.14), 0.08, (Math.random() - 0.5) * 0.24);
    prop.yaw += (Math.random() - 0.5) * 0.9;

    // Re-pick smoothly using whichever arm is closer
    if (this.config.taskId === 'block-stack') {
      this.activeArm = prop.pos.x + dirX * 0.08 < 0 ? 'left' : 'right';
    }
  }

  private getActiveProp(): DynamicProp | null {
    if (this.config.taskId === 'block-stack') {
      return this.blocks[Math.min(this.activeBlockIdx, this.blocks.length - 1)] ?? null;
    }
    if (this.config.taskId === 'marker-insert') {
      return this.markerProp;
    }
    return this.cubeProp;
  }

  private handleResize = (): void => {
    if (this.disposed) return;
    const w = this.container.clientWidth || window.innerWidth;
    const h = this.container.clientHeight || window.innerHeight;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  };

  private handlePointerDown = (e: PointerEvent): void => {
    this.pointerDownPos = { x: e.clientX, y: e.clientY };
  };

  private handlePointerUp = (e: PointerEvent): void => {
    // Only treat as a bench click if pointer barely moved (not an orbit drag)
    const dist = Math.hypot(e.clientX - this.pointerDownPos.x, e.clientY - this.pointerDownPos.y);
    if (dist > 6) return;

    const rect = this.renderer.domElement.getBoundingClientRect();
    this._pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    this._pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

    this._raycaster.setFromCamera(this._pointer, this.camera);
    if (this._raycaster.ray.intersectPlane(this._plane, this._v3a)) {
      // Clamp interactive Goal Pad strictly inside dual-arm reachable zone
      const gx = THREE.MathUtils.clamp(this._v3a.x, -0.22, 0.22);
      const gz = THREE.MathUtils.clamp(this._v3a.z, -0.01, 0.23);

      // Ignore clicks far outside the optical bench
      if (Math.abs(this._v3a.x) <= BENCH_W * 0.48 && Math.abs(this._v3a.z - 0.02) <= BENCH_D * 0.48) {
        this.goalPos = { x: gx, y: 0, z: gz };
        this.syncGoalVisuals();
        this.onGoalMoved?.(this.goalPos);
      }
    }
  };

  private handleContextLost = (e: Event): void => {
    e.preventDefault();
    this.contextLost = true;
  };

  private handleContextRestored = (): void => {
    this.contextLost = false;
  };

  private scheduleNextFrame(): void {
    if (this.disposed) return;
    if (this.isSoftwareGl) {
      const gl = this.renderer.getContext() as WebGL2RenderingContext;
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
      const poll = () => {
        if (this.disposed) return;
        const state = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
        if (state === gl.UNSIGNALED) {
          this.frameId = window.setTimeout(poll, 6);
        } else {
          if (sync) gl.deleteSync(sync);
          this.frameId = window.setTimeout(this.tick, 75);
        }
      };
      this.frameId = window.setTimeout(poll, 6);
    } else {
      this.frameId = requestAnimationFrame(this.tick);
    }
  }

  private tick = (): void => {
    if (this.disposed) return;
    const now = performance.now();
    const rawDt = Math.min(0.05, Math.max(0.001, (now - this.lastFrameTs) / 1000));
    this.lastFrameTs = now;

    // 1. Smooth camera preset interpolation
    if (this.camAnimActive) {
      const lambda = 5.5;
      this.camera.position.x = THREE.MathUtils.damp(this.camera.position.x, this.camTargetPos.x, lambda, rawDt);
      this.camera.position.y = THREE.MathUtils.damp(this.camera.position.y, this.camTargetPos.y, lambda, rawDt);
      this.camera.position.z = THREE.MathUtils.damp(this.camera.position.z, this.camTargetPos.z, lambda, rawDt);
      this.controls.target.x = THREE.MathUtils.damp(this.controls.target.x, this.camTargetLook.x, lambda, rawDt);
      this.controls.target.y = THREE.MathUtils.damp(this.controls.target.y, this.camTargetLook.y, lambda, rawDt);
      this.controls.target.z = THREE.MathUtils.damp(this.controls.target.z, this.camTargetLook.z, lambda, rawDt);

      if (
        this.camera.position.distanceTo(this.camTargetPos) < 0.004 &&
        this.controls.target.distanceTo(this.camTargetLook) < 0.004
      ) {
        this.camAnimActive = false;
      }
    }
    this.controls.update();

    // 2. Step robotic physics, task state machine & JEPA/SADL world model
    const dt = this.config.paused ? 0 : rawDt * this.config.simSpeed;
    this.stepSimulation(dt, now);

    // 3. Capture 3-camera RGB policy inputs & render main viewport
    if (!this.contextLost) {
      this.renderAllSensorFeeds(now);
      this.renderer.render(this.scene, this.camera);
    }

    this.scheduleNextFrame();
  };

  private stepSimulation(dt: number, nowMs: number): void {
    if (dt > 0) {
      this.simTime += dt;
      this.phaseTimer += dt;
      if (this.disturbanceTimer > 0) {
        this.disturbanceTimer = Math.max(0, this.disturbanceTimer - dt);
      }
    }

    // Integrate free prop physics (sliding friction + gravity + workbench bounds)
    this.stepPropPhysics(dt);

    const activeProp = this.getActiveProp();
    if (!activeProp) return;

    // Compute current world tip positions via FK
    const leftTip = forwardPiperTip(this.leftJoints, LEFT_BASE, LEFT_BASE_YAW);
    const rightTip = forwardPiperTip(this.rightJoints, RIGHT_BASE, RIGHT_BASE_YAW);

    // Determine nominal task waypoints for Left and Right arms
    const {
      leftTarget,
      rightTarget,
      activeNominalWaypoint,
      phaseLabel,
    } = this.computeTaskWaypoints(activeProp);

    // Run JEPA + SADL + INTACT-Zero / CEM Policy Engine
    const activeTip = this.activeArm === 'left' ? leftTip : rightTip;
    const policyOut = this.engine.step(
      Math.max(dt, 0.008),
      {
        leftTip,
        rightTip,
        objectPos: { x: activeProp.pos.x, y: activeProp.pos.y, z: activeProp.pos.z },
        objectYaw: activeProp.yaw,
        goalPos: this.goalPos,
        goalYaw: this.goalYaw,
        gripperClosed:
          this.activeArm === 'left' ? 1 - this.leftJoints.gripper : 1 - this.rightJoints.gripper,
        simTime: this.simTime,
      },
      activeTip,
      activeNominalWaypoint,
      this.config
    );

    // Apply real latent bias from representation collapse onto the active arm target
    // (When SADL is active, bias is near zero; when SADL is off, representation collapse causes drift!)
    const activeTarget = this.activeArm === 'left' ? leftTarget : rightTarget;
    activeTarget.position.x += policyOut.latentBias.x;
    activeTarget.position.y = Math.max(0.025, activeTarget.position.y + policyOut.latentBias.y);
    activeTarget.position.z += policyOut.latentBias.z;
    activeTarget.roll += policyOut.yawBias;

    // Solve 6-DOF IK for both arms and damp smoothly (CEM search has slightly heavier stepped damping)
    const desiredLeft = solvePiperIK(leftTarget, LEFT_BASE, LEFT_BASE_YAW);
    const desiredRight = solvePiperIK(rightTarget, RIGHT_BASE, RIGHT_BASE_YAW);

    const motionLambda =
      this.config.policyMode === 'jepa-cem'
        ? 4.6
        : this.config.policyMode === 'jepa-no-sadl'
          ? 5.8
          : 9.2;

    if (dt > 0) {
      this.dampJoints(this.leftJoints, desiredLeft, motionLambda, dt);
      this.dampJoints(this.rightJoints, desiredRight, motionLambda, dt);
    }

    this.leftArm.setJointAngles(this.leftJoints);
    this.rightArm.setJointAngles(this.rightJoints);

    // Keep held prop locked tightly to the gripping arm's actual world pinch center
    this.syncHeldProps();

    // Advance task phase transitions based on true physical proximity
    if (dt > 0) {
      const updatedLeftTip = forwardPiperTip(this.leftJoints, LEFT_BASE, LEFT_BASE_YAW);
      const updatedRightTip = forwardPiperTip(this.rightJoints, RIGHT_BASE, RIGHT_BASE_YAW);
      this.advancePhaseStateMachine(
        activeProp,
        updatedLeftTip,
        updatedRightTip,
        policyOut.collapseRatio,
        policyOut.latentBias
      );
    }

    // Update 3D Action Chunk ribbon & CEM rollout arcs
    this.updateTrajectoryVisuals(activeTip, policyOut.actionChunk, policyOut.cemCandidates, policyOut.collapseRatio);

    // Subtle visual goal pad feedback
    this.syncGoalVisuals();
    this.mats.goalPadMat.emissiveIntensity =
      policyOut.collapseRatio > 0.45 ? 0.25 : 0.45 + Math.sin(this.simTime * 3.2) * 0.12;
    this.mats.goalPadMat.emissive.setHex(
      policyOut.collapseRatio > 0.45 ? 0xdc2626 : 0x1d4ed8
    );

    // Push throttled telemetry to React UI (~18 Hz)
    if (nowMs - this.lastTelemetryPush >= 55) {
      this.lastTelemetryPush = nowMs;
      this.onTelemetry({
        policyMode: this.config.policyMode,
        taskId: this.config.taskId,
        domainMode: this.config.domainMode,
        phaseLabel,
        cycleCount: this.cycleCount,
        successCount: this.successCount,
        attemptCount: this.attemptCount,
        inferenceLatencyMs: policyOut.inferenceLatencyMs,
        latentDistance: policyOut.latentDistance,
        effectiveRank: policyOut.effectiveRank,
        maxRank: 16,
        encoderSupply: policyOut.encoderSupply,
        projectorDemand: policyOut.projectorDemand,
        sadlLoss: policyOut.sadlLoss,
        collapseRatio: policyOut.collapseRatio,
        singularValues: policyOut.singularValues,
        latentTrail: policyOut.latentTrail,
        goalLatent2D: policyOut.goalLatent2D,
        predictedLatent2D: policyOut.predictedLatent2D,
        disturbanceActive: this.disturbanceTimer > 0,
      });
    }
  }

  private stepPropPhysics(dt: number): void {
    if (dt <= 0) return;
    const allProps = [...this.blocks, this.markerProp, this.cubeProp];
    const friction = this.config.domainMode === 'real-zero-shot' ? 6.5 : 8.0;

    for (const p of allProps) {
      if (!p.mesh.visible || p.heldBy !== null) continue;

      // Apply gravity if above workbench / stack height
      const restY =
        p.stackedIndex >= 0 && this.config.taskId === 'block-stack'
          ? p.stackedIndex * 0.046 + p.halfHeight
          : p.halfHeight;

      if (p.pos.y > restY + 0.001 || Math.abs(p.vel.y) > 0.001) {
        p.vel.y -= 9.81 * dt;
        p.pos.y += p.vel.y * dt;
        if (p.pos.y <= restY) {
          p.pos.y = restY;
          p.vel.y = Math.abs(p.vel.y) > 0.18 ? -p.vel.y * 0.22 : 0;
        }
      }

      // Horizontal sliding with exponential damping
      if (Math.hypot(p.vel.x, p.vel.z) > 0.0005) {
        p.pos.x += p.vel.x * dt;
        p.pos.z += p.vel.z * dt;
        const damp = Math.exp(-friction * dt);
        p.vel.x *= damp;
        p.vel.z *= damp;

        // Keep strictly inside reachable workspace on bench
        p.pos.x = THREE.MathUtils.clamp(p.pos.x, -0.25, 0.25);
        p.pos.z = THREE.MathUtils.clamp(p.pos.z, -0.02, 0.24);
      }

      p.mesh.position.copy(p.pos);
      p.mesh.rotation.set(0, p.yaw, 0);
    }
  }

  private syncHeldProps(): void {
    const allProps = [...this.blocks, this.markerProp, this.cubeProp];
    for (const p of allProps) {
      if (!p.mesh.visible || p.heldBy === null) continue;
      const arm = p.heldBy === 'left' ? this.leftArm : this.rightArm;
      const joints = p.heldBy === 'left' ? this.leftJoints : this.rightJoints;
      arm.getGripperWorldPosition(this._v3b);
      p.pos.copy(this._v3b);
      if (this.config.taskId === 'marker-insert') {
        // Gripper holds upper barrel of marker
        p.pos.y -= 0.014;
      }
      p.yaw = joints.j6 + (p.heldBy === 'left' ? LEFT_BASE_YAW : RIGHT_BASE_YAW) + joints.j1;
      p.mesh.position.copy(p.pos);
      p.mesh.rotation.set(0, p.yaw, 0);
    }
  }

  private computeTaskWaypoints(prop: DynamicProp): {
    leftTarget: { position: Vec3; pitch: number; roll: number; gripper: number };
    rightTarget: { position: Vec3; pitch: number; roll: number; gripper: number };
    activeNominalWaypoint: Vec3;
    phaseLabel: string;
  } {
    const leftRest = {
      position: { x: -0.24, y: 0.22, z: -0.02 },
      pitch: -Math.PI / 2,
      roll: 0,
      gripper: 0.9,
    };
    const rightRest = {
      position: { x: 0.24, y: 0.22, z: -0.02 },
      pitch: -Math.PI / 2,
      roll: 0,
      gripper: 0.9,
    };

    const pickHoverY = this.config.taskId === 'marker-insert' ? 0.175 : 0.145;
    const pickGraspY =
      this.config.taskId === 'marker-insert' ? prop.pos.y + 0.016 : prop.pos.y + 0.004;

    const placeY =
      this.config.taskId === 'block-stack'
        ? this.activeBlockIdx * 0.046 + prop.halfHeight + 0.004
        : this.config.taskId === 'marker-insert'
          ? 0.088
          : prop.halfHeight + 0.004;

    const placeHoverY =
      this.config.taskId === 'marker-insert' ? 0.195 : placeY + 0.115;

    const handoverPos: Vec3 = { x: 0.0, y: 0.225, z: 0.08 };

    let activeTarget = this.activeArm === 'left' ? leftRest : rightRest;
    let phaseLabel = 'Encoding Intent';

    switch (this.phase) {
      case 'approach-pick':
        phaseLabel = 'Approach Object';
        activeTarget.position = { x: prop.pos.x, y: pickHoverY, z: prop.pos.z };
        activeTarget.roll = prop.yaw;
        activeTarget.gripper = 0.95;
        break;
      case 'descend-pick':
        phaseLabel = 'Precision Grasp';
        activeTarget.position = { x: prop.pos.x, y: pickGraspY, z: prop.pos.z };
        activeTarget.roll = prop.yaw;
        activeTarget.gripper = 0.92;
        break;
      case 'close-grip':
        phaseLabel = 'Closing Gripper';
        activeTarget.position = { x: prop.pos.x, y: pickGraspY, z: prop.pos.z };
        activeTarget.roll = prop.yaw;
        activeTarget.gripper = this.config.taskId === 'marker-insert' ? 0.12 : 0.34;
        break;
      case 'lift-carry':
        phaseLabel =
          this.config.taskId === 'bimanual-cube'
            ? 'Lift to Handover'
            : 'Transport to Goal';
        activeTarget.position =
          this.config.taskId === 'bimanual-cube'
            ? { ...handoverPos }
            : { x: prop.pos.x, y: Math.max(pickHoverY + 0.04, placeHoverY), z: prop.pos.z };
        activeTarget.roll = prop.yaw;
        activeTarget.gripper = this.config.taskId === 'marker-insert' ? 0.12 : 0.34;
        break;
      case 'handover-reach':
        phaseLabel = 'Bimanual Handover';
        // Left holds cube steady at center, Right approaches from right side
        leftRest.position = { ...handoverPos };
        leftRest.pitch = -Math.PI / 2;
        leftRest.gripper = 0.34;
        rightRest.position = { x: handoverPos.x + 0.042, y: handoverPos.y, z: handoverPos.z };
        rightRest.pitch = -0.75;
        rightRest.roll = 0;
        rightRest.gripper = 0.95;
        activeTarget = rightRest;
        break;
      case 'handover-transfer':
        phaseLabel = 'Transfer & Rotate';
        leftRest.position = { x: handoverPos.x - 0.06, y: handoverPos.y + 0.03, z: handoverPos.z };
        leftRest.gripper = 0.95;
        rightRest.position = { ...handoverPos };
        rightRest.pitch = -Math.PI / 2;
        rightRest.roll = this.goalYaw;
        rightRest.gripper = 0.34;
        activeTarget = rightRest;
        break;
      case 'align-goal':
        phaseLabel =
          this.config.taskId === 'marker-insert'
            ? 'Coaxial Alignment'
            : 'Align to Goal Pose';
        activeTarget.position = { x: this.goalPos.x, y: placeHoverY, z: this.goalPos.z };
        activeTarget.roll = this.goalYaw;
        activeTarget.gripper = this.config.taskId === 'marker-insert' ? 0.12 : 0.34;
        break;
      case 'descend-place':
        phaseLabel =
          this.config.taskId === 'marker-insert'
            ? 'Inserting Marker'
            : 'Placing at Goal';
        activeTarget.position = { x: this.goalPos.x, y: placeY, z: this.goalPos.z };
        activeTarget.roll = this.goalYaw;
        activeTarget.gripper = this.config.taskId === 'marker-insert' ? 0.12 : 0.34;
        break;
      case 'release':
        phaseLabel = 'Release Object';
        activeTarget.position = { x: this.goalPos.x, y: placeY, z: this.goalPos.z };
        activeTarget.roll = this.goalYaw;
        activeTarget.gripper = 0.95;
        break;
      case 'retreat':
        phaseLabel = 'Retracting';
        activeTarget.position = { x: this.goalPos.x, y: placeHoverY + 0.02, z: this.goalPos.z };
        activeTarget.roll = this.goalYaw;
        activeTarget.gripper = 0.95;
        break;
      case 'cycle-complete':
        phaseLabel = 'Goal Reached';
        break;
    }

    return {
      leftTarget: leftRest,
      rightTarget: rightRest,
      activeNominalWaypoint: { ...activeTarget.position },
      phaseLabel,
    };
  }

  private advancePhaseStateMachine(
    prop: DynamicProp,
    leftTip: Vec3,
    rightTip: Vec3,
    collapseRatio: number,
    latentBias: Vec3
  ): void {
    const tip = this.activeArm === 'left' ? leftTip : rightTip;
    const isCollapsed = collapseRatio > 0.45;
    const biasDist = Math.hypot(latentBias.x, latentBias.z);
    const speedFactor = this.config.policyMode === 'jepa-cem' ? 1.35 : 1.0;

    switch (this.phase) {
      case 'approach-pick': {
        const d = Math.hypot(tip.x - prop.pos.x, tip.z - prop.pos.z);
        if ((d < 0.032 && this.phaseTimer > 0.32 * speedFactor) || this.phaseTimer > 1.35 * speedFactor) {
          this.phase = 'descend-pick';
          this.phaseTimer = 0;
        }
        break;
      }
      case 'descend-pick': {
        const targetY = this.config.taskId === 'marker-insert' ? prop.pos.y + 0.016 : prop.pos.y + 0.004;
        const d = Math.hypot(tip.x - prop.pos.x, tip.y - targetY, tip.z - prop.pos.z);
        if ((d < 0.028 && this.phaseTimer > 0.28 * speedFactor) || this.phaseTimer > 1.2 * speedFactor) {
          this.phase = 'close-grip';
          this.phaseTimer = 0;
        }
        break;
      }
      case 'close-grip': {
        if (this.phaseTimer > 0.34 * speedFactor) {
          const xyErr = Math.hypot(tip.x - prop.pos.x, tip.z - prop.pos.z);
          // If representation collapse caused large lateral grasp miss, visibly knock/miss the object!
          if (isCollapsed && xyErr > 0.03) {
            this.attemptCount += 1;
            prop.vel.set((tip.x - prop.pos.x) * 2.2, 0.02, (tip.z - prop.pos.z) * 2.2);
            this.phase = 'approach-pick';
            this.phaseTimer = 0;
          } else {
            prop.heldBy = this.activeArm;
            this.phase = 'lift-carry';
            this.phaseTimer = 0;
          }
        }
        break;
      }
      case 'lift-carry': {
        if (this.phaseTimer > 0.48 * speedFactor) {
          if (this.config.taskId === 'bimanual-cube') {
            this.activeArm = 'right';
            this.phase = 'handover-reach';
          } else {
            this.phase = 'align-goal';
          }
          this.phaseTimer = 0;
        }
        break;
      }
      case 'handover-reach': {
        const d = Math.hypot(rightTip.x - 0.042, rightTip.y - 0.225, rightTip.z - 0.08);
        if ((d < 0.045 && this.phaseTimer > 0.45 * speedFactor) || this.phaseTimer > 1.4 * speedFactor) {
          prop.heldBy = 'right';
          this.phase = 'handover-transfer';
          this.phaseTimer = 0;
        }
        break;
      }
      case 'handover-transfer': {
        if (this.phaseTimer > 0.42 * speedFactor) {
          this.phase = 'align-goal';
          this.phaseTimer = 0;
        }
        break;
      }
      case 'align-goal': {
        const d = Math.hypot(tip.x - this.goalPos.x, tip.z - this.goalPos.z);
        if ((d < 0.036 && this.phaseTimer > 0.35 * speedFactor) || this.phaseTimer > 1.35 * speedFactor) {
          this.phase = 'descend-place';
          this.phaseTimer = 0;
        }
        break;
      }
      case 'descend-place': {
        if (this.phaseTimer > 0.56 * speedFactor) {
          // For precision marker insertion, if SADL is collapsed, the marker hits the aluminum rim and fails!
          if (this.config.taskId === 'marker-insert' && isCollapsed && biasDist > 0.022) {
            if (!this.collapsedMissLatch) {
              this.attemptCount += 1;
              this.collapsedMissLatch = true;
            }
            if (this.phaseTimer > 1.15) {
              this.collapsedMissLatch = false;
              this.phase = 'align-goal';
              this.phaseTimer = 0;
            }
          } else {
            this.phase = 'release';
            this.phaseTimer = 0;
          }
        }
        break;
      }
      case 'release': {
        if (this.phaseTimer > 0.26 * speedFactor) {
          prop.heldBy = null;
          this.attemptCount += 1;
          const placeErr = Math.hypot(prop.pos.x - this.goalPos.x, prop.pos.z - this.goalPos.z);
          const tol = this.config.taskId === 'marker-insert' ? 0.028 : 0.046;

          if (placeErr <= tol && !isCollapsed) {
            // Snap cleanly into exact seated pose
            if (this.config.taskId === 'block-stack') {
              prop.stackedIndex = this.activeBlockIdx;
              prop.pos.set(
                this.goalPos.x,
                this.activeBlockIdx * 0.046 + prop.halfHeight,
                this.goalPos.z
              );
              prop.yaw = this.goalYaw;
            } else if (this.config.taskId === 'marker-insert') {
              prop.pos.set(this.goalPos.x, 0.072, this.goalPos.z);
              prop.yaw = 0;
            } else {
              prop.pos.set(this.goalPos.x, prop.halfHeight, this.goalPos.z);
              prop.yaw = this.goalYaw;
            }
            prop.vel.set(0, 0, 0);
            prop.mesh.position.copy(prop.pos);
            prop.mesh.rotation.set(0, prop.yaw, 0);
            this.successCount += 1;
          } else {
            // Collapsed placement drops off-center / tumbles slightly
            prop.vel.set(latentBias.x * 1.4, -0.05, latentBias.z * 1.4);
          }

          this.phase = 'retreat';
          this.phaseTimer = 0;
        }
        break;
      }
      case 'retreat': {
        if (this.phaseTimer > 0.45 * speedFactor) {
          if (this.config.taskId === 'block-stack' && this.activeBlockIdx < this.blocks.length - 1) {
            this.activeBlockIdx += 1;
            const nextProp = this.blocks[this.activeBlockIdx];
            this.activeArm = nextProp.pos.x < 0 ? 'left' : 'right';
            this.phase = 'approach-pick';
            this.phaseTimer = 0;
          } else {
            this.cycleCount += 1;
            this.phase = 'cycle-complete';
            this.phaseTimer = 0;
          }
        }
        break;
      }
      case 'cycle-complete': {
        if (this.phaseTimer > 1.35) {
          // Loop cleanly to next episode while preserving current Goal Pad & counters
          const savedGoal = { ...this.goalPos };
          this.setupTask(this.config.taskId);
          this.goalPos = savedGoal;
          this.syncGoalVisuals();
        }
        break;
      }
    }
  }

  private dampJoints(cur: JointAngles, target: JointAngles, lambda: number, dt: number): void {
    cur.j1 = THREE.MathUtils.damp(cur.j1, target.j1, lambda, dt);
    cur.j2 = THREE.MathUtils.damp(cur.j2, target.j2, lambda, dt);
    cur.j3 = THREE.MathUtils.damp(cur.j3, target.j3, lambda, dt);
    cur.j4 = THREE.MathUtils.damp(cur.j4, target.j4, lambda, dt);
    cur.j5 = THREE.MathUtils.damp(cur.j5, target.j5, lambda, dt);
    cur.j6 = THREE.MathUtils.damp(cur.j6, target.j6, lambda, dt);
    cur.gripper = THREE.MathUtils.damp(cur.gripper, target.gripper, lambda * 1.5, dt);
  }

  private updateTrajectoryVisuals(
    activeTip: Vec3,
    actionChunk: Vec3[],
    cemCandidates: CemCandidate[],
    collapseRatio: number
  ): void {
    const showChunk = this.config.showActionChunk && this.phase !== 'cycle-complete';
    this.actionLine.visible = showChunk;

    if (showChunk && actionChunk.length > 0) {
      // Color-code trajectory: Cobalt Blue (INTACT-Zero healthy), Amber (CEM), Red (Collapsed)
      if (collapseRatio > 0.45) {
        this.actionLineMat.color.setHex(0xef4444);
      } else if (this.config.policyMode === 'jepa-cem') {
        this.actionLineMat.color.setHex(0xfbbf24);
      } else {
        this.actionLineMat.color.setHex(0x3b82f6);
      }

      this.actionLinePositions[0] = activeTip.x;
      this.actionLinePositions[1] = activeTip.y;
      this.actionLinePositions[2] = activeTip.z;

      for (let i = 0; i < 8; i++) {
        const pt = actionChunk[Math.min(i, actionChunk.length - 1)];
        const o = (i + 1) * 3;
        this.actionLinePositions[o] = pt.x;
        this.actionLinePositions[o + 1] = pt.y;
        this.actionLinePositions[o + 2] = pt.z;

        const dot = this.actionDotMeshes[i];
        dot.visible = true;
        dot.position.set(pt.x, pt.y, pt.z);
        const s = 0.65 + (i / 8) * 0.5;
        dot.scale.setScalar(s);
      }
      (this.actionLine.geometry.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    } else {
      for (const dot of this.actionDotMeshes) dot.visible = false;
    }

    // Update CEM rollout fan lines
    const showCem =
      this.config.showActionChunk &&
      this.config.policyMode === 'jepa-cem' &&
      cemCandidates.length > 0 &&
      this.phase !== 'cycle-complete';

    for (let c = 0; c < this.cemLines.length; c++) {
      const line = this.cemLines[c];
      if (!showCem || c >= cemCandidates.length) {
        line.visible = false;
        continue;
      }
      const cand = cemCandidates[c];
      line.visible = true;
      line.material = cand.isElite ? this.cemEliteMat : this.cemNormalMat;
      const buf = this.cemLineBuffers[c];
      const count = Math.min(9, cand.points.length);
      for (let k = 0; k < count; k++) {
        buf[k * 3] = cand.points[k].x;
        buf[k * 3 + 1] = cand.points[k].y;
        buf[k * 3 + 2] = cand.points[k].z;
      }
      (line.geometry.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    }
  }

  public dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.frameId);
    clearTimeout(this.frameId);

    window.removeEventListener('resize', this.handleResize);
    this.renderer.domElement.removeEventListener('pointerdown', this.handlePointerDown);
    this.renderer.domElement.removeEventListener('pointerup', this.handlePointerUp);
    this.renderer.domElement.removeEventListener('webglcontextlost', this.handleContextLost);
    this.renderer.domElement.removeEventListener('webglcontextrestored', this.handleContextRestored);

    this.controls.dispose();
    this.leftArm.dispose();
    this.rightArm.dispose();
    this.mats.dispose();
    this.sensorTarget.dispose();
    for (const g of this.extraGeometries) g.dispose();
    for (const m of this.extraMaterials) m.dispose();
    if (this.envTex) this.envTex.dispose();

    this.renderer.dispose();
    if (this.renderer.domElement.parentNode === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}

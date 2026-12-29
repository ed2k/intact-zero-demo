import * as THREE from 'three';
import { PIPER_DIMS } from './kinematics';
import type { LabMaterialSet } from './materials';
import type { JointAngles } from './types';

/**
 * Multi-part procedural 6-DOF AgileX PiPER robotic manipulator assembly.
 * Composed of 12+ machined sub-components (bolted pedestal, harmonic-drive collars,
 * beveled upper boom, twin-strut forearm, wrist RGB-D camera, and motorized parallel-jaw gripper).
 *
 * Joint hierarchy strictly matches `solvePiperIK` / `forwardPiperTip`:
 *   root (base at y = 0, rotated by baseYawOffset)
 *     -> j1Group (rotates Y by j1)
 *       -> j2Group (at y = baseHeight, rotates X by j2)
 *         -> j3Group (at y = upperArm, rotates X by j3)
 *           -> j4Group (rotates Y by j4)
 *             -> j5Group (at y = forearm, rotates X by j5)
 *               -> j6Group (rotates Y by j6)
 *                 -> gripperTipMarker (at y = wristOffset)
 */
export class PiperRobotArm {
  public readonly root: THREE.Group;
  private readonly j1Group: THREE.Group;
  private readonly j2Group: THREE.Group;
  private readonly j3Group: THREE.Group;
  private readonly j4Group: THREE.Group;
  private readonly j5Group: THREE.Group;
  private readonly j6Group: THREE.Group;
  public readonly wristCamera: THREE.PerspectiveCamera;
  public readonly wristFrustum: THREE.LineSegments;
  private readonly leftFinger: THREE.Group;
  private readonly rightFinger: THREE.Group;
  private readonly tipAnchor: THREE.Object3D;
  private readonly geometries: THREE.BufferGeometry[] = [];
  private readonly localMaterials: THREE.Material[] = [];

  constructor(mats: LabMaterialSet, accentOverride?: THREE.Material) {
    this.root = new THREE.Group();
    const accentMat = accentOverride ?? mats.accentCobalt;

    const reg = <T extends THREE.BufferGeometry>(g: T): T => {
      this.geometries.push(g);
      return g;
    };

    const castRec = (mesh: THREE.Mesh) => {
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      return mesh;
    };

    // --- 0. Grounded contact shadow disc + bolted mounting flange pedestal ---
    const shadowPlane = new THREE.Mesh(
      reg(new THREE.PlaneGeometry(0.24, 0.24)),
      mats.contactShadowMat
    );
    shadowPlane.rotation.x = -Math.PI / 2;
    shadowPlane.position.y = 0.002;
    this.root.add(shadowPlane);

    // Base flange plate
    const baseFlange = castRec(
      new THREE.Mesh(reg(new THREE.CylinderGeometry(0.068, 0.074, 0.016, 24)), mats.anodizedDark)
    );
    baseFlange.position.y = 0.008;
    this.root.add(baseFlange);

    // 6 radial mounting hex bolts on flange
    const boltGeo = reg(new THREE.CylinderGeometry(0.0045, 0.0045, 0.006, 6));
    for (let i = 0; i < 6; i++) {
      const a = (i / 6) * Math.PI * 2;
      const bolt = new THREE.Mesh(boltGeo, mats.machinedAluminum);
      bolt.position.set(Math.cos(a) * 0.056, 0.018, Math.sin(a) * 0.056);
      this.root.add(bolt);
    }

    // Stationary lower housing cylinder
    const baseBarrel = castRec(
      new THREE.Mesh(reg(new THREE.CylinderGeometry(0.048, 0.055, 0.048, 24)), mats.anodizedDark)
    );
    baseBarrel.position.y = 0.04;
    this.root.add(baseBarrel);

    // Anodized rotary seal collar
    const baseCollar = castRec(
      new THREE.Mesh(reg(new THREE.CylinderGeometry(0.0505, 0.0505, 0.01, 24)), accentMat)
    );
    baseCollar.position.y = 0.066;
    this.root.add(baseCollar);

    // --- 1. J1 Rotary Turret ---
    this.j1Group = new THREE.Group();
    this.root.add(this.j1Group);

    const turretNeck = castRec(
      new THREE.Mesh(reg(new THREE.CylinderGeometry(0.045, 0.048, 0.045, 24)), mats.chassisWhite)
    );
    turretNeck.position.y = 0.092;
    this.j1Group.add(turretNeck);

    // Dual-sided shoulder yoke brackets
    const yokeGeo = reg(new THREE.BoxGeometry(0.016, 0.052, 0.064));
    const yokeL = castRec(new THREE.Mesh(yokeGeo, mats.chassisWhite));
    yokeL.position.set(-0.036, PIPER_DIMS.baseHeight - 0.008, 0);
    const yokeR = castRec(new THREE.Mesh(yokeGeo, mats.chassisWhite));
    yokeR.position.set(0.036, PIPER_DIMS.baseHeight - 0.008, 0);
    this.j1Group.add(yokeL, yokeR);

    // --- 2. J2 Shoulder Pitch Joint ---
    this.j2Group = new THREE.Group();
    this.j2Group.position.set(0, PIPER_DIMS.baseHeight, 0);
    this.j1Group.add(this.j2Group);

    // Horizontal harmonic-drive actuator drum along X
    const shoulderDrum = castRec(
      new THREE.Mesh(reg(new THREE.CylinderGeometry(0.038, 0.038, 0.092, 24)), mats.anodizedDark)
    );
    shoulderDrum.rotation.z = Math.PI / 2;
    this.j2Group.add(shoulderDrum);

    // Machined aluminum end-caps on shoulder drum
    const capGeo = reg(new THREE.CylinderGeometry(0.028, 0.028, 0.098, 20));
    const shoulderCap = castRec(new THREE.Mesh(capGeo, mats.machinedAluminum));
    shoulderCap.rotation.z = Math.PI / 2;
    this.j2Group.add(shoulderCap);

    // Beveled extruded upper-arm link boom (from y = 0 to y = upperArm)
    const boomShape = new THREE.Shape();
    const wBot = 0.026;
    const wTop = 0.021;
    const len1 = PIPER_DIMS.upperArm;
    boomShape.moveTo(-wBot, 0.01);
    boomShape.lineTo(wBot, 0.01);
    boomShape.lineTo(wTop, len1 - 0.01);
    boomShape.lineTo(-wTop, len1 - 0.01);
    boomShape.closePath();

    const boomGeo = reg(
      new THREE.ExtrudeGeometry(boomShape, {
        depth: 0.04,
        bevelEnabled: true,
        bevelThickness: 0.005,
        bevelSize: 0.004,
        bevelSegments: 2,
      })
    );
    boomGeo.translate(0, 0, -0.02);
    const upperBoom = castRec(new THREE.Mesh(boomGeo, mats.chassisWhite));
    this.j2Group.add(upperBoom);

    // Side structural dark trim ribs + cable guide on upper arm
    const ribGeo = reg(new THREE.BoxGeometry(0.056, len1 * 0.62, 0.012));
    const upperRib = castRec(new THREE.Mesh(ribGeo, mats.anodizedDark));
    upperRib.position.set(0, len1 * 0.5, 0);
    this.j2Group.add(upperRib);

    const accentStripe = castRec(
      new THREE.Mesh(reg(new THREE.BoxGeometry(0.058, len1 * 0.34, 0.005)), accentMat)
    );
    accentStripe.position.set(0, len1 * 0.5, 0);
    this.j2Group.add(accentStripe);

    // --- 3. J3 Elbow Pitch Joint ---
    this.j3Group = new THREE.Group();
    this.j3Group.position.set(0, PIPER_DIMS.upperArm, 0);
    this.j2Group.add(this.j3Group);

    const elbowDrum = castRec(
      new THREE.Mesh(reg(new THREE.CylinderGeometry(0.031, 0.031, 0.074, 24)), mats.anodizedDark)
    );
    elbowDrum.rotation.z = Math.PI / 2;
    this.j3Group.add(elbowDrum);

    const elbowCap = castRec(
      new THREE.Mesh(reg(new THREE.CylinderGeometry(0.021, 0.021, 0.08, 20)), mats.machinedAluminum)
    );
    elbowCap.rotation.z = Math.PI / 2;
    this.j3Group.add(elbowCap);

    // --- 4. J4 Forearm Roll & Twin-Strut Forearm ---
    this.j4Group = new THREE.Group();
    this.j3Group.add(this.j4Group);

    const len2 = PIPER_DIMS.forearm;

    // Lower forearm tapered sleeve
    const forearmBase = castRec(
      new THREE.Mesh(reg(new THREE.CylinderGeometry(0.024, 0.028, len2 * 0.42, 20)), mats.chassisWhite)
    );
    forearmBase.position.y = len2 * 0.22;
    this.j4Group.add(forearmBase);

    // J4 anodized rotary ring
    const j4Ring = castRec(
      new THREE.Mesh(reg(new THREE.CylinderGeometry(0.025, 0.025, 0.009, 20)), accentMat)
    );
    j4Ring.position.y = len2 * 0.44;
    this.j4Group.add(j4Ring);

    // Upper forearm machined aluminum tube + dual side struts
    const forearmTube = castRec(
      new THREE.Mesh(reg(new THREE.CylinderGeometry(0.019, 0.023, len2 * 0.48, 20)), mats.anodizedDark)
    );
    forearmTube.position.y = len2 * 0.7;
    this.j4Group.add(forearmTube);

    const strutGeo = reg(new THREE.CylinderGeometry(0.005, 0.005, len2 * 0.44, 10));
    const strutL = castRec(new THREE.Mesh(strutGeo, mats.machinedAluminum));
    strutL.position.set(-0.022, len2 * 0.68, 0);
    const strutR = castRec(new THREE.Mesh(strutGeo, mats.machinedAluminum));
    strutR.position.set(0.022, len2 * 0.68, 0);
    this.j4Group.add(strutL, strutR);

    // --- 5. J5 Wrist Pitch Assembly ---
    this.j5Group = new THREE.Group();
    this.j5Group.position.set(0, PIPER_DIMS.forearm, 0);
    this.j4Group.add(this.j5Group);

    const wristDrum = castRec(
      new THREE.Mesh(reg(new THREE.CylinderGeometry(0.022, 0.022, 0.054, 20)), mats.anodizedDark)
    );
    wristDrum.rotation.z = Math.PI / 2;
    this.j5Group.add(wristDrum);

    const wristCap = castRec(
      new THREE.Mesh(reg(new THREE.CylinderGeometry(0.014, 0.014, 0.058, 16)), mats.machinedAluminum)
    );
    wristCap.rotation.z = Math.PI / 2;
    this.j5Group.add(wristCap);

    // --- 6. J6 Wrist Roll + Wrist RGB-D Camera + Parallel-Jaw Gripper ---
    this.j6Group = new THREE.Group();
    this.j5Group.add(this.j6Group);

    const wristNeck = castRec(
      new THREE.Mesh(reg(new THREE.CylinderGeometry(0.017, 0.02, 0.026, 16)), mats.chassisWhite)
    );
    wristNeck.position.y = 0.018;
    this.j6Group.add(wristNeck);

    // Compact wrist-mounted RGB-D camera pod (signature INTACT-Zero dual-view eye-in-hand sensor)
    const camHousing = castRec(
      new THREE.Mesh(reg(new THREE.BoxGeometry(0.036, 0.014, 0.016)), mats.anodizedDark)
    );
    camHousing.position.set(0, 0.032, 0.024);
    this.j6Group.add(camHousing);

    const lensGeo = reg(new THREE.CylinderGeometry(0.004, 0.004, 0.004, 12));
    const lensL = new THREE.Mesh(lensGeo, mats.cameraLens);
    lensL.position.set(-0.009, 0.039, 0.024);
    const lensR = new THREE.Mesh(lensGeo, mats.cameraLens);
    lensR.position.set(0.009, 0.039, 0.024);
    this.j6Group.add(lensL, lensR);

    // Real eye-in-hand PerspectiveCamera mounted on the wrist camera pod
    this.wristCamera = new THREE.PerspectiveCamera(64, 160 / 100, 0.014, 4.0);
    this.wristCamera.position.set(0, 0.044, 0.038);
    this.wristCamera.up.set(0, 0, 1);
    this.wristCamera.lookAt(0, 0.24, -0.006);
    this.j6Group.add(this.wristCamera);

    // Subtle eye-in-hand FOV frustum indicator sweeping with the wrist
    const fOrigin = new THREE.Vector3(0, 0.044, 0.034);
    const fDist = 0.14;
    const fW = 0.072;
    const fH = 0.046;
    const fC = [
      new THREE.Vector3(-fW, 0.044 + fDist, 0.02 - fH),
      new THREE.Vector3(fW, 0.044 + fDist, 0.02 - fH),
      new THREE.Vector3(fW, 0.044 + fDist, 0.02 + fH),
      new THREE.Vector3(-fW, 0.044 + fDist, 0.02 + fH),
    ];
    const fVerts: number[] = [];
    for (let i = 0; i < 4; i++) {
      fVerts.push(fOrigin.x, fOrigin.y, fOrigin.z, fC[i].x, fC[i].y, fC[i].z);
      const next = fC[(i + 1) % 4];
      fVerts.push(fC[i].x, fC[i].y, fC[i].z, next.x, next.y, next.z);
    }
    const wfGeo = reg(new THREE.BufferGeometry());
    wfGeo.setAttribute('position', new THREE.Float32BufferAttribute(fVerts, 3));
    const wfMat = new THREE.LineBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.22,
    });
    this.localMaterials.push(wfMat);
    this.wristFrustum = new THREE.LineSegments(wfGeo, wfMat);
    this.j6Group.add(this.wristFrustum);

    // Gripper linear actuator rail body
    const gripperBase = castRec(
      new THREE.Mesh(reg(new THREE.BoxGeometry(0.072, 0.024, 0.028)), mats.anodizedDark)
    );
    gripperBase.position.y = 0.042;
    this.j6Group.add(gripperBase);

    // Polished linear guide rail across gripper body
    const linearRail = castRec(
      new THREE.Mesh(reg(new THREE.BoxGeometry(0.068, 0.006, 0.031)), mats.machinedAluminum)
    );
    linearRail.position.y = 0.048;
    this.j6Group.add(linearRail);

    // Parallel-jaw sliding fingers (articulated along +/- X)
    const buildFinger = (sign: number): THREE.Group => {
      const fg = new THREE.Group();
      fg.position.set(sign * 0.022, 0.054, 0);

      // Machined aluminum finger carriage & stem
      const stem = castRec(
        new THREE.Mesh(reg(new THREE.BoxGeometry(0.009, 0.032, 0.016)), mats.machinedAluminum)
      );
      stem.position.set(0, 0.016, 0);
      fg.add(stem);

      // Angled fingertip extension
      const tip = castRec(
        new THREE.Mesh(reg(new THREE.BoxGeometry(0.007, 0.022, 0.015)), mats.anodizedDark)
      );
      tip.position.set(-sign * 0.003, 0.037, 0);
      fg.add(tip);

      // High-friction matte rubber contact pad
      const pad = castRec(
        new THREE.Mesh(reg(new THREE.BoxGeometry(0.0045, 0.022, 0.017)), mats.rubberGrip)
      );
      pad.position.set(-sign * 0.0065, 0.038, 0);
      fg.add(pad);

      return fg;
    };

    this.leftFinger = buildFinger(-1);
    this.rightFinger = buildFinger(1);
    this.j6Group.add(this.leftFinger, this.rightFinger);

    // Exact pinch-center tip anchor matching PIPER_DIMS.wristOffset
    this.tipAnchor = new THREE.Object3D();
    this.tipAnchor.position.set(0, PIPER_DIMS.wristOffset, 0);
    this.j6Group.add(this.tipAnchor);
  }

  public setJointAngles(angles: JointAngles): void {
    this.j1Group.rotation.y = angles.j1;
    this.j2Group.rotation.x = angles.j2;
    this.j3Group.rotation.x = angles.j3;
    this.j4Group.rotation.y = angles.j4;
    this.j5Group.rotation.x = angles.j5;
    this.j6Group.rotation.y = angles.j6;

    // Parallel jaw aperture: closed = 0.013m half-width (grasping 26-44mm props), open = 0.035m
    const halfGap = 0.013 + angles.gripper * 0.024;
    this.leftFinger.position.x = -halfGap;
    this.rightFinger.position.x = halfGap;
  }

  public getGripperWorldPosition(out: THREE.Vector3): THREE.Vector3 {
    this.root.updateMatrixWorld(true);
    return this.tipAnchor.getWorldPosition(out);
  }

  public dispose(): void {
    for (const g of this.geometries) g.dispose();
    for (const m of this.localMaterials) m.dispose();
  }
}

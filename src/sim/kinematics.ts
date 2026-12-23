import type { JointAngles, Vec3 } from './types';

/**
 * Kinematic dimensions of the AgileX PiPER 6-DOF desktop manipulator (meters, scaled 1:1 to Three.js world units).
 * Base sits at local Y = 0 on the workbench surface.
 */
export const PIPER_DIMS = {
  baseHeight: 0.123, // Base pedestal to shoulder axis
  upperArm: 0.285, // Shoulder to elbow length
  forearm: 0.25, // Elbow to wrist center length
  wristOffset: 0.092, // Wrist pitch pivot to gripper tip pinch center
  minReach: 0.08,
  maxReach: 0.515,
};

export interface IKTarget {
  position: Vec3; // World position of gripper pinch center
  pitch: number; // Desired end-effector pitch from vertical (-PI/2 = straight down, 0 = horizontal)
  roll: number; // Wrist roll around gripper axis
  gripper: number; // 0..1
}

/**
 * Clamp helper
 */
function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

/**
 * Analytical wrist-decoupled 6-DOF Inverse Kinematics solver for a PiPER arm mounted at `basePos`
 * with base facing angle `baseYawOffset`.
 *
 * Local arm frame:
 *  +Y = up
 *  +Z = forward reach direction in the arm's neutral orientation (j1 = 0)
 *  +X = right
 */
export function solvePiperIK(
  target: IKTarget,
  basePos: Vec3,
  baseYawOffset: number
): JointAngles {
  // 1. Transform target into arm base local frame
  const dxW = target.position.x - basePos.x;
  const dyW = target.position.y - basePos.y;
  const dzW = target.position.z - basePos.z;

  const cosB = Math.cos(-baseYawOffset);
  const sinB = Math.sin(-baseYawOffset);

  const lx = dxW * cosB - dzW * sinB;
  const lz = dxW * sinB + dzW * cosB;
  const ly = dyW;

  // 2. Base yaw (j1): rotate around Y so wrist lies in the arm's vertical reach plane (+Z)
  const horizDist = Math.hypot(lx, lz);
  const j1 = horizDist > 1e-4 ? Math.atan2(lx, lz) : 0;

  // 3. Wrist center in the 2D planar reach frame (r = radial distance, y = height above shoulder)
  // Tool pitch `pitch` is measured relative to horizontal:
  //   pitch = -PI/2 => tool points straight down (-Y)
  //   pitch = 0     => tool points radially outward (+R)
  const toolCos = Math.cos(target.pitch);
  const toolSin = Math.sin(target.pitch);

  // Back off from gripper pinch center along the negative tool axis to get wrist center
  const wristR = horizDist - PIPER_DIMS.wristOffset * toolCos;
  const wristY = ly - PIPER_DIMS.baseHeight - PIPER_DIMS.wristOffset * toolSin;

  // 4. Planar 2-link IK for shoulder (j2) and elbow (j3) — elbow-up configuration
  const L1 = PIPER_DIMS.upperArm;
  const L2 = PIPER_DIMS.forearm;

  let dist = Math.hypot(wristR, wristY);
  const maxR = (L1 + L2) * 0.985;
  const minR = Math.abs(L1 - L2) + 0.04;

  let rClamped = wristR;
  let yClamped = wristY;
  if (dist > maxR && dist > 1e-5) {
    const scale = maxR / dist;
    rClamped *= scale;
    yClamped *= scale;
    dist = maxR;
  } else if (dist < minR && dist > 1e-5) {
    const scale = minR / dist;
    rClamped *= scale;
    yClamped *= scale;
    dist = minR;
  }

  // Law of cosines for internal angles
  const cosElbow = clamp((dist * dist - L1 * L1 - L2 * L2) / (2 * L1 * L2), -1, 1);
  // Elbow-up: forearm bends downward relative to upper arm => negative angle in our +X rotation convention
  const elbowBend = Math.acos(cosElbow); // 0..PI

  const alpha = Math.atan2(yClamped, rClamped); // Elevation of wrist from horizontal
  const cosBeta = clamp((dist * dist + L1 * L1 - L2 * L2) / (2 * L1 * dist), -1, 1);
  const beta = Math.acos(cosBeta);

  // Upper arm elevation above horizontal (elbow-up means shoulder elevates by alpha + beta)
  const shoulderElev = alpha + beta;

  // In Three.js mesh hierarchy:
  // Shoulder link points along +Y when j2 = 0. Rotating around +X by positive angle pitches forward toward +Z.
  // Specifically, angle from +Y toward +Z is (PI/2 - shoulderElev).
  const j2 = clamp(Math.PI / 2 - shoulderElev, -1.35, 1.75);

  // Elbow link points along +Y relative to upper arm when j3 = 0.
  // Positive rotation around +X pitches further forward/downward toward +Z/-Y.
  const j3 = clamp(elbowBend, 0.12, 2.72);

  // Forearm pitch from +Y toward +Z is (j2 + j3).
  // Tool axis points along +Y relative to wrist when (j2 + j3 + j5) = 0.
  // Desired tool direction from +Y toward +Z is (PI/2 - target.pitch).
  const desiredToolAngleFromUp = Math.PI / 2 - target.pitch;
  const j5 = clamp(desiredToolAngleFromUp - (j2 + j3), -1.95, 1.95);

  // Forearm roll stays neutral; wrist roll aligns gripper fingers
  const j4 = 0;
  const j6 = target.roll - j1;

  return {
    j1: clamp(j1, -2.65, 2.65),
    j2,
    j3,
    j4,
    j5,
    j6,
    gripper: clamp(target.gripper, 0, 1),
  };
}

/**
 * Forward kinematics: computes world position of the gripper pinch tip from joint angles.
 */
export function forwardPiperTip(
  joints: JointAngles,
  basePos: Vec3,
  baseYawOffset: number
): Vec3 {
  const { baseHeight, upperArm, forearm, wristOffset } = PIPER_DIMS;

  const theta1 = joints.j2;
  const theta2 = joints.j2 + joints.j3;
  const theta3 = joints.j2 + joints.j3 + joints.j5;

  const r =
    upperArm * Math.sin(theta1) +
    forearm * Math.sin(theta2) +
    wristOffset * Math.sin(theta3);
  const y =
    baseHeight +
    upperArm * Math.cos(theta1) +
    forearm * Math.cos(theta2) +
    wristOffset * Math.cos(theta3);

  const worldYaw = baseYawOffset + joints.j1;
  return {
    x: basePos.x + r * Math.sin(worldYaw),
    y: basePos.y + y,
    z: basePos.z + r * Math.cos(worldYaw),
  };
}

export function createHomeJoints(): JointAngles {
  return {
    j1: 0,
    j2: 0.35,
    j3: 1.45,
    j4: 0,
    j5: 1.25,
    j6: 0,
    gripper: 0.85,
  };
}

import { useLayoutEffect, useMemo, useRef } from 'react'
import { useFrame } from '@react-three/fiber'
import type { ThreeEvent } from '@react-three/fiber'
import { Text } from '@react-three/drei'
import { BufferGeometry, Float32BufferAttribute, Group, LatheGeometry, Matrix4, Mesh, MeshStandardMaterial, Quaternion, Vector2, Vector3, Euler } from 'three'
import { useThree } from '@react-three/fiber'
import { destinations } from '../content'

export type SceneTransitionPhase = 'HOME' | 'ENTERING_BRACELET' | 'ENTERING_OVERLAP' | 'ENTERING_HAND' | 'LIVE' | 'RETURNING_HAND' | 'RETURNING_BRACELET'

const step = Math.PI * 2 / destinations.length
// Initial carousel angle for the bracelet buttons.
const handRoll = 75 * Math.PI / 180

// Home-screen bracelet controls. Position uses scene units (XYZ); rotation uses
// degrees. Adjust these directly; the bracelet never reads hand.glb or its bones.
const HOME_BRACELET_CONTROLS = {
  position: { x: 7.8, y: 0.2, z: 0 },
  rotationDegrees: { x: 0, y: 90, z: 90 },
  scale: 0.55,
}

// Set the total axial width in model centimetres here. Buttons/panels follow the
// same range; the ring radius stays fixed and the scene scale is applied once.
function getBraceletWidthLayout(widthCm: number) {
  const totalWidth = Math.max(0.8, widthCm)
  const wristSide = Math.min(0.18, totalWidth * 0.2)
  const elbowSide = totalWidth - wristSide
  const edgeInset = Math.min(0.12, totalWidth * 0.08)
  return {
    wristSide,
    elbowSide,
    edgeInset,
    buttonScale: Math.min(1.35, Math.sqrt(totalWidth / 3.2)),
    panelStart: -elbowSide,
    panelEnd: wristSide,
  }
}

// Change this one value to set the bracelet's width in centimetres.
const BRACELET_WIDTH_CM = 4
const braceletWidth = getBraceletWidthLayout(BRACELET_WIDTH_CM)

function getHomeBraceletTransform() {
  return {
    position: new Vector3(HOME_BRACELET_CONTROLS.position.x, HOME_BRACELET_CONTROLS.position.y, HOME_BRACELET_CONTROLS.position.z),
    rotation: new Quaternion().setFromEuler(new Euler(
      HOME_BRACELET_CONTROLS.rotationDegrees.x * Math.PI / 180,
      HOME_BRACELET_CONTROLS.rotationDegrees.y * Math.PI / 180,
      HOME_BRACELET_CONTROLS.rotationDegrees.z * Math.PI / 180,
      'ZYX',
    )),
    scale: HOME_BRACELET_CONTROLS.scale,
  }
}

function makePanelGeometry(panelRadius: number, panelStart: number, panelEnd: number) {
  const geometry = new BufferGeometry()
  const positions: number[] = []
  const indices: number[] = []
  const cols = 24
  const rows = 8
  const panelStep = step - Math.PI / 90
  for (let row = 0; row <= rows; row++) {
      const y = panelStart + (panelEnd - panelStart) * row / rows
    for (let col = 0; col <= cols; col++) {
      const theta = -panelStep / 2 + panelStep * col / cols
      positions.push(panelRadius * Math.sin(theta), y, panelRadius * Math.cos(theta))
    }
  }
  for (let row = 0; row < rows; row++) for (let col = 0; col < cols; col++) {
    const a = row * (cols + 1) + col
    const b = a + cols + 1
    indices.push(a, b, a + 1, b, b + 1, a + 1)
  }
  geometry.setAttribute('position', new Float32BufferAttribute(positions, 3))
  geometry.setIndex(indices)
  geometry.computeVertexNormals()
  return geometry
}

function Panel({ index, active, onSelect, panelRadius, panelStart, panelEnd, buttonScale }: { index: number; active: number; onSelect: (index: number) => void; panelRadius: number; panelStart: number; panelEnd: number; buttonScale: number }) {
  const panel = destinations[index]
  const geometry = useMemo(() => makePanelGeometry(panelRadius, panelStart, panelEnd), [panelRadius, panelStart, panelEnd])
  const isActive = index === active
  const labelCenter = (panelStart + panelEnd) / 2
  return <group rotation={[0, index * step, 0]}>
    <mesh geometry={geometry} castShadow receiveShadow onClick={(event: ThreeEvent<MouseEvent>) => { event.stopPropagation(); onSelect(index) }}>
      <meshStandardMaterial color={isActive ? '#292216' : '#151515'} metalness={.82} roughness={.26} emissive={isActive ? '#5b4318' : '#120e08'} emissiveIntensity={isActive ? .35 : .08} side={2} />
    </mesh>
    <Text position={[0, labelCenter + .17 * buttonScale, panelRadius + .045]} fontSize={.34 * buttonScale} color={isActive ? '#e5c36a' : '#a98235'} anchorX="center" anchorY="middle">{panel.glyph}</Text>
    <Text position={[0, labelCenter - .2 * buttonScale, panelRadius + .045]} fontSize={(panel.label.length > 7 ? .13 : .16) * buttonScale} color="#eae5da" anchorX="center" anchorY="middle" letterSpacing={-.025}>{panel.label}</Text>
  </group>
}

export function Bracelet3D({ active, phase, onSelect, onExitComplete, onReturnComplete }: { active: number; phase: SceneTransitionPhase; onSelect: (index: number) => void; onExitComplete: () => void; onReturnComplete: () => void }) {
  const { viewport } = useThree()
  const homeTransform = useMemo(() => getHomeBraceletTransform(), [])
  const anchor = useRef<Group>(null)
  const root = useRef<Group>(null)
  const glowMaterials = useRef<{ material: MeshStandardMaterial; base: number }[]>([])
  const exitWorldMatrix = useRef<Matrix4 | null>(null)
  const transition = useRef<{ phase: SceneTransitionPhase; progress: number; fromPosition: Vector3; fromQuaternion: Quaternion; fromScale: Vector3; completed: boolean }>({ phase, progress: 1, fromPosition: new Vector3(), fromQuaternion: new Quaternion(), fromScale: new Vector3(1, 1, 1), completed: false })
  const drag = useRef<{ x: number; angle: number; lastX: number; lastTime: number; velocity: number } | null>(null)
  const target = useRef(handRoll - active * step)
  // Keep the unwrapped step count so crossing the last/first panel never reverses or jumps.
  const stepPosition = useRef(active)
  const pendingRoute = useRef<number | null>(null)
  const wristRadius = 2.8
  const innerRadius = wristRadius * .95
  const outerRadius = innerRadius + .28
  const panelRadius = outerRadius + .10
  const { wristSide, elbowSide, edgeInset, panelStart, panelEnd, buttonScale } = braceletWidth
  const profile = useMemo(() => new LatheGeometry([
    new Vector2(innerRadius, -elbowSide), new Vector2(outerRadius - .08, -elbowSide),
    new Vector2(outerRadius, -elbowSide + .08), new Vector2(outerRadius, wristSide - .08),
    new Vector2(outerRadius - .08, wristSide), new Vector2(innerRadius, wristSide),
    new Vector2(innerRadius - .02, wristSide - .07), new Vector2(innerRadius - .02, -elbowSide + .07),
  ], 128), [innerRadius, outerRadius, elbowSide, wristSide])

  useLayoutEffect(() => {
    if (root.current) root.current.rotation.y = target.current
    glowMaterials.current = []
    root.current?.traverse((object) => {
      if (!(object instanceof Mesh)) return
      const materials = Array.isArray(object.material) ? object.material : [object.material]
      for (const material of materials) {
        if (material instanceof MeshStandardMaterial && material.emissiveIntensity > 0) {
          glowMaterials.current.push({ material, base: material.emissiveIntensity })
        }
      }
    })
  }, [])

  useLayoutEffect(() => {
    const count = destinations.length
    const normalizedCurrent = ((stepPosition.current % count) + count) % count
    const normalizedTarget = ((active % count) + count) % count
    const forward = (normalizedTarget - normalizedCurrent + count) % count
    const delta = forward <= count / 2 ? forward : forward - count
    stepPosition.current += delta
    target.current = handRoll - stepPosition.current * step
  }, [active])

  const select = (index: number, navigate = true) => {
    if (phase !== 'HOME' && phase !== 'LIVE') return
    const count = destinations.length
    const normalized = ((index % count) + count) % count
    const current = ((stepPosition.current % count) + count) % count
    const forward = (normalized - current + count) % count
    const delta = forward <= count / 2 ? forward : forward - count
    stepPosition.current += delta
    target.current = handRoll - stepPosition.current * step
    pendingRoute.current = navigate ? normalized : null
  }

  useFrame((_, delta) => {
    if (!root.current || !anchor.current) return
    const parent = anchor.current.parent
    if (!parent) return
    parent.updateWorldMatrix(true, false)
    const wristPosition = homeTransform.position.clone()
    parent.worldToLocal(wristPosition)
    const wristRotation = homeTransform.rotation.clone()

    const animation = transition.current
    if (animation.phase !== phase) {
      const continuesBraceletExit = animation.phase === 'ENTERING_BRACELET' && phase === 'ENTERING_OVERLAP'
      animation.phase = phase
      if (!continuesBraceletExit) {
        animation.progress = 0
        animation.completed = false
        animation.fromPosition.copy(anchor.current.position)
        animation.fromQuaternion.copy(anchor.current.quaternion)
        animation.fromScale.copy(anchor.current.scale)
      }
      root.current.visible = phase === 'HOME' || phase === 'ENTERING_BRACELET' || phase === 'ENTERING_OVERLAP' || phase === 'RETURNING_BRACELET'
    }

    let glow = 1
    if (phase === 'HOME') {
      anchor.current.position.copy(wristPosition)
      anchor.current.quaternion.copy(wristRotation)
      anchor.current.scale.setScalar(homeTransform.scale)
      exitWorldMatrix.current = null
    } else if (phase === 'ENTERING_BRACELET' || (phase === 'ENTERING_OVERLAP' && !exitWorldMatrix.current) || phase === 'RETURNING_BRACELET') {
      const isExiting = phase === 'ENTERING_BRACELET' || phase === 'ENTERING_OVERLAP'
      const duration = isExiting ? 1.8 : .9
      animation.progress = Math.min(1, animation.progress + delta / duration)
      const eased = animation.progress * animation.progress * (3 - 2 * animation.progress)
      if (isExiting) {
        const parentScale = parent.getWorldScale(new Vector3()).x || 1
        const exitDistance = viewport.width * 1.25 / parentScale
        anchor.current.position.copy(wristPosition).add(new Vector3(0, -exitDistance * eased, 0))
        glow = 1 - eased
        if (animation.progress >= 1 && !animation.completed) {
          anchor.current.updateWorldMatrix(true, false)
          exitWorldMatrix.current = anchor.current.matrixWorld.clone()
          root.current.visible = false
          animation.completed = true
          onExitComplete()
        }
      } else {
        anchor.current.position.lerpVectors(animation.fromPosition, wristPosition, eased)
        anchor.current.quaternion.slerpQuaternions(animation.fromQuaternion, homeTransform.rotation, eased)
        anchor.current.scale.lerpVectors(animation.fromScale, new Vector3(homeTransform.scale, homeTransform.scale, homeTransform.scale), eased)
        glow = eased
        if (animation.progress >= 1 && !animation.completed) {
          anchor.current.position.copy(wristPosition)
          anchor.current.quaternion.copy(homeTransform.rotation)
          anchor.current.scale.setScalar(homeTransform.scale)
          animation.completed = true
          onReturnComplete()
        }
      }
    } else if ((phase === 'ENTERING_OVERLAP' || phase === 'ENTERING_HAND' || phase === 'LIVE' || phase === 'RETURNING_HAND') && exitWorldMatrix.current) {
      const localMatrix = parent.matrixWorld.clone().invert().multiply(exitWorldMatrix.current)
      localMatrix.decompose(anchor.current.position, anchor.current.quaternion, anchor.current.scale)
      glow = 0
    } else {
      anchor.current.position.copy(wristPosition)
      anchor.current.quaternion.copy(wristRotation)
    }
    for (const { material, base } of glowMaterials.current) material.emissiveIntensity = base * glow

    if (drag.current) return
    const difference = target.current - root.current.rotation.y
    root.current.rotation.y += difference * (1 - Math.exp(-8 * delta))
    if (Math.abs(difference) < .008 && pendingRoute.current !== null) {
      const page = pendingRoute.current
      pendingRoute.current = null
      if (phase === 'HOME' || phase === 'LIVE') onSelect(page)
    }
  })

  const pointerDown = (event: ThreeEvent<PointerEvent>) => {
    if (phase !== 'HOME' && phase !== 'LIVE') return
    event.stopPropagation()
    pendingRoute.current = null
    const pointerTarget = event.nativeEvent.target
    if (pointerTarget instanceof Element) pointerTarget.setPointerCapture(event.pointerId)
    const now = performance.now()
    drag.current = { x: event.clientX, angle: root.current?.rotation.y ?? 0, lastX: event.clientX, lastTime: now, velocity: 0 }
  }
  const pointerMove = (event: ThreeEvent<PointerEvent>) => {
    if (phase !== 'HOME' && phase !== 'LIVE') return
    const state = drag.current
    if (!state || !root.current) return
    const now = performance.now()
    const dx = event.clientX - state.lastX
    const dt = Math.max(1, now - state.lastTime)
    state.velocity = dx / dt
    state.lastX = event.clientX
    state.lastTime = now
    root.current.rotation.y = state.angle + (event.clientX - state.x) * .009
  }
  const pointerUp = () => {
    if (phase !== 'HOME' && phase !== 'LIVE') { drag.current = null; return }
    if (!drag.current || !root.current) return
    const projected = root.current.rotation.y + drag.current.velocity * 85 * -.009
    drag.current = null
    stepPosition.current = Math.round((handRoll - projected) / step)
    target.current = handRoll - stepPosition.current * step
    pendingRoute.current = null
  }
  const wheel = (event: ThreeEvent<WheelEvent>) => {
    if (phase !== 'HOME' && phase !== 'LIVE') return
    event.stopPropagation()
    const current = ((stepPosition.current % destinations.length) + destinations.length) % destinations.length
    select(current + (event.deltaY > 0 ? 1 : -1), false)
  }
  return <group ref={anchor} name="IndependentBraceletObject">
    <group ref={root} name="BraceletRotation" onPointerDown={pointerDown} onPointerMove={pointerMove} onPointerUp={pointerUp} onPointerCancel={pointerUp} onWheel={wheel}>
    <mesh geometry={profile} castShadow receiveShadow>
      <meshStandardMaterial color="#151515" metalness={.94} roughness={.2} />
    </mesh>
    {[-elbowSide + edgeInset, wristSide - edgeInset].map(y => <mesh key={y} position={[0, y, 0]} rotation={[Math.PI / 2, 0, 0]} castShadow receiveShadow>
      <torusGeometry args={[outerRadius - .04, .045, 12, 128]} />
      <meshStandardMaterial color="#a98235" metalness={.94} roughness={.22} />
    </mesh>)}
    {destinations.map((destination, index) => <Panel key={destination.id} index={index} active={active} onSelect={select} panelRadius={panelRadius} panelStart={panelStart} panelEnd={panelEnd} buttonScale={buttonScale} />)}
    </group>
  </group>
}

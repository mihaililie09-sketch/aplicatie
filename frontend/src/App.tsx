import { Canvas } from '@react-three/fiber'
import { Suspense, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { useGLTF } from '@react-three/drei'
import { useFrame, useThree } from '@react-three/fiber'
import { AdditiveBlending, ACESFilmicToneMapping, AmbientLight, Bone, Box3, BufferGeometry, DirectionalLight, DoubleSide, Euler, Float32BufferAttribute, Group, HemisphereLight, Mesh, MeshBasicMaterial, PMREMGenerator, PointLight, Quaternion, Raycaster, SRGBColorSpace, Vector3 } from 'three'
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js'
import { AnimatePresence, motion } from 'framer-motion'
import { Activity, Cpu, Languages, ShoppingBag, UsersRound } from 'lucide-react'
import { Bracelet3D, type SceneTransitionPhase } from './components/Bracelet3D'
import { destinations, interfaceCopy, pageCopy, type DestinationId } from './content'
import './App.css'

const navigationIcons = { device: Cpu, live: Activity, translate: Languages, about: UsersRound, shop: ShoppingBag } satisfies Record<DestinationId, typeof Cpu>

function SectionNavigation({ active, onNavigate }: { active: number; onNavigate: (index: number) => void }) {
  return <nav className="section-navigation" aria-label={interfaceCopy.navigation}>
    {destinations.map((destination, index) => {
      const Icon = navigationIcons[destination.id]
      return <button key={destination.id} className={`section-navigation__item${active === index ? ' is-active' : ''}`} type="button" title={destination.label} aria-label={destination.label} aria-current={active === index ? 'page' : undefined} onClick={() => onNavigate(index)}>
        <Icon size={19} strokeWidth={1.7} aria-hidden="true" />
        <span className="section-navigation__tooltip" aria-hidden="true">{destination.label}</span>
      </button>
    })}
  </nav>
}

function EditorialPage({ id }: { id: DestinationId }) {
  const content = pageCopy[id]
  const label = destinations.find((destination) => destination.id === id)?.label
  return <motion.section className={`route-panel route-panel--${id}`} initial={{ opacity: 0, x: -18 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0, x: -12 }} transition={{ duration: .28 }}>
    <span className="route-kicker">NERVA / {label}</span>
    <h1>{content.title}</h1>
    <p className="route-subtitle">{content.subtitle}</p>
    <p className="route-description">{content.description}</p>
    {content.product && <article className="product-showcase">
      <span className="product-showcase__orbit" aria-hidden="true"><ShoppingBag size={21} strokeWidth={1.4} /></span>
      <div className="product-showcase__copy">
        <span className="product-showcase__eyebrow">{interfaceCopy.shopShowcase}</span>
        <h2>{content.product.name}</h2>
        <p>{content.product.description}</p>
        <span className="product-showcase__status">{content.product.status}</span>
      </div>
    </article>}
    {content.sections?.map((section) => <div className="route-section" key={section.title}>
      <h2>{section.title}</h2>
      <p>{section.body}</p>
    </div>)}
  </motion.section>
}

function resolveRouteIndex(pathname: string) {
  const slug = pathname.replace(/^\/+|\/+$/g, '')
  return destinations.findIndex((destination) => destination.id === slug)
}

function LightTriangle({ source, fromX, toX, opacity, fade, phase }: { source: Vector3; fromX: number; toX: number; opacity: number; fade: React.RefObject<number>; phase: SceneTransitionPhase }) {
  const { scene, viewport } = useThree()
  const triangle = useRef<Mesh>(null)
  const material = useRef<MeshBasicMaterial>(null)
  const resolved = useRef(false)
  const raycaster = useMemo(() => new Raycaster(), [])
  const sampleCount = 18
  const geometry = useMemo(() => new BufferGeometry(), [viewport.width, viewport.height, fromX, toX])
  useEffect(() => {
    resolved.current = false
    return () => geometry.dispose()
  }, [geometry])
  useLayoutEffect(() => { resolved.current = false }, [phase])
  useFrame(() => {
    const beam = triangle.current
    if (!beam || resolved.current) return
    const hand = scene.getObjectByName('Hand')
    if (!hand) return
    hand.updateWorldMatrix(true, false)
    const bottomY = -viewport.height / 2
    const rayEndY = source.y + (bottomY - source.y) * 2
    const edgePoints: Vector3[] = []
    for (let index = 0; index <= sampleCount; index++) {
      const x = fromX + (toX - fromX) * index / sampleCount
      const destination = new Vector3(x, rayEndY, 0)
      const direction = destination.clone().sub(source).normalize()
      let endPoint = destination
      raycaster.set(source, direction)
      raycaster.near = 0
      raycaster.far = source.distanceTo(destination)
      const firstHit = raycaster.intersectObject(hand, true)[0]
      if (firstHit) endPoint = firstHit.point.clone()
      edgePoints.push(endPoint)
    }
    const positions: number[] = []
    for (let index = 0; index < sampleCount; index++) {
      positions.push(source.x, source.y, source.z, edgePoints[index].x, edgePoints[index].y, edgePoints[index].z, edgePoints[index + 1].x, edgePoints[index + 1].y, edgePoints[index + 1].z)
    }
    geometry.setAttribute('position', new Float32BufferAttribute(positions, 3))
    geometry.computeVertexNormals()
    geometry.computeBoundingSphere()
    resolved.current = true
  })
  useFrame(() => {
    if (!material.current) return
    const rayFactor = Math.max(0, Math.min(1, (fade.current - 0.8) / 0.2))
    material.current.opacity = opacity * rayFactor
  })
  return <mesh ref={triangle} geometry={geometry} renderOrder={1}>
    <meshBasicMaterial ref={material} color="#fff3dd" transparent opacity={opacity} depthWrite={false} side={DoubleSide} blending={AdditiveBlending} toneMapped={false} />
  </mesh>
}

function LightShafts({ fade, phase }: { fade: React.RefObject<number>; phase: SceneTransitionPhase }) {
  const source = useMemo(() => new Vector3(-9, 12, 3.5), [])
  const { viewport } = useThree()
  const left = -viewport.width * 0.34
  const right = viewport.width * 0.48
  const segment = (right - left) / 3
  return <group>
    {[0, 1, 2].map((index) => <LightTriangle key={index} source={source} fromX={left + segment * index} toX={left + segment * (index + 1)} opacity={index === 1 ? 0.008 : 0.013} fade={fade} phase={phase} />)}
  </group>
}

function StudioEnvironment({ fade }: { fade: React.RefObject<number> }) {
  const { gl, scene } = useThree()
  useEffect(() => {
    const generator = new PMREMGenerator(gl)
    const room = new RoomEnvironment()
    const target = generator.fromScene(room, 0.04)
    const previousEnvironment = scene.environment
    const previousIntensity = scene.environmentIntensity
    scene.environment = target.texture
    scene.environmentIntensity = 0.576 * fade.current
    return () => {
      scene.environment = previousEnvironment
      scene.environmentIntensity = previousIntensity
      target.dispose()
      generator.dispose()
    }
  }, [gl, scene])
  useFrame(() => { scene.environmentIntensity = 0.576 * fade.current })
  return null
}

function SceneLighting({ phase, fade }: { phase: SceneTransitionPhase; fade: React.MutableRefObject<number> }) {
  const ambient = useRef<AmbientLight>(null)
  const hemisphere = useRef<HemisphereLight>(null)
  const key = useRef<DirectionalLight>(null)
  const fill = useRef<DirectionalLight>(null)
  const rim = useRef<DirectionalLight>(null)
  const gold = useRef<PointLight>(null)
  const initialFade = phase === 'LIVE' || phase === 'RETURNING_HAND' || phase === 'ENTERING_OVERLAP' || phase === 'ENTERING_HAND' ? 0.8 : 1
  const animation = useRef({ phase, from: initialFade, target: initialFade, progress: 1, duration: 0 })
  useFrame((_, delta) => {
    const state = animation.current
    if (state.phase !== phase) {
      state.phase = phase
      state.from = fade.current
      state.progress = 0
      state.target = phase === 'ENTERING_OVERLAP' || phase === 'ENTERING_HAND' || phase === 'LIVE' || phase === 'RETURNING_HAND' ? 0.8 : 1
      state.duration = phase === 'ENTERING_OVERLAP' || phase === 'ENTERING_HAND' ? 1.5 : phase === 'RETURNING_BRACELET' ? .9 : 0
    }
    if (state.duration === 0) fade.current = state.target
    else {
      state.progress = Math.min(1, state.progress + delta / state.duration)
      const eased = 0.5 - Math.cos(Math.PI * state.progress) / 2
      fade.current = state.from + (state.target - state.from) * eased
    }
    const intensity = fade.current
    if (ambient.current) ambient.current.intensity = .336 * intensity
    if (hemisphere.current) hemisphere.current.intensity = .92 * intensity
    if (key.current) key.current.intensity = 2.56 * intensity
    if (fill.current) fill.current.intensity = .496 * intensity
    if (rim.current) rim.current.intensity = .84 * intensity
    if (gold.current) gold.current.intensity = .336 * intensity
  })
  return <>
    <ambientLight ref={ambient} intensity={.336} />
    <hemisphereLight ref={hemisphere} args={['#eee9df', '#30261e', .92]} />
    <directionalLight ref={key} position={[-9, 12, 12]} color="#fff1df" intensity={2.56} castShadow shadow-mapSize-width={2048} shadow-mapSize-height={2048} shadow-camera-left={-18} shadow-camera-right={18} shadow-camera-top={16} shadow-camera-bottom={-16} shadow-camera-near={1} shadow-camera-far={55} shadow-bias={-0.00015} shadow-normalBias={0.025} shadow-radius={4} />
    <directionalLight ref={fill} position={[9, 1, 8]} color="#e7edf5" intensity={.496} />
    <directionalLight ref={rim} position={[4, 9, -8]} color="#fff4e8" intensity={.84} />
    <pointLight ref={gold} position={[-3, -5, 5]} color="#c98d42" intensity={.336} distance={26} decay={2} />
  </>
}

function CameraTransition({ phase }: { phase: SceneTransitionPhase }) {
  const { camera } = useThree()
  const home = useRef<{ position: Vector3; quaternion: Quaternion } | null>(null)
  const animation = useRef<{ phase: SceneTransitionPhase; fromPosition: Vector3; fromQuaternion: Quaternion; targetPosition: Vector3; targetQuaternion: Quaternion; progress: number; active: boolean }>({ phase, fromPosition: new Vector3(), fromQuaternion: new Quaternion(), targetPosition: new Vector3(), targetQuaternion: new Quaternion(), progress: 1, active: false })
  useLayoutEffect(() => {
    if (!home.current) home.current = { position: camera.position.clone(), quaternion: camera.quaternion.clone() }
  }, [camera])
  useFrame((_, delta) => {
    if (!home.current) return
    const state = animation.current
    if (state.phase !== phase) {
      state.phase = phase
      if (phase === 'ENTERING_OVERLAP' || phase === 'ENTERING_HAND' || phase === 'RETURNING_HAND') {
        state.fromPosition.copy(camera.position)
        state.fromQuaternion.copy(camera.quaternion)
        if (phase === 'ENTERING_OVERLAP' || phase === 'ENTERING_HAND') {
          state.targetPosition.copy(home.current.position).multiplyScalar(1.5)
          state.targetQuaternion.copy(home.current.quaternion)
        } else {
          state.targetPosition.copy(home.current.position)
          state.targetQuaternion.copy(home.current.quaternion)
        }
        state.progress = 0
        state.active = true
      }
    }
    if (state.active) {
      state.progress = Math.min(1, state.progress + delta / 1.5)
      const eased = 0.5 - Math.cos(Math.PI * state.progress) / 2
      camera.position.lerpVectors(state.fromPosition, state.targetPosition, eased)
      camera.quaternion.slerpQuaternions(state.fromQuaternion, state.targetQuaternion, eased)
      camera.updateMatrixWorld()
      if (state.progress >= 1) {
        camera.position.copy(state.targetPosition)
        camera.quaternion.copy(state.targetQuaternion)
        camera.updateMatrixWorld()
        state.active = false
      }
    } else if (phase === 'HOME') {
      camera.position.copy(home.current.position)
      camera.quaternion.copy(home.current.quaternion)
    }
  })
  return null
}

function HandModel({ active, phase, onSelect, onBraceletExitComplete, onBraceletReturnComplete, onHandLiveComplete, onHandHomeComplete }: { active: number; phase: SceneTransitionPhase; onSelect: (index: number) => void; onBraceletExitComplete: () => void; onBraceletReturnComplete: () => void; onHandLiveComplete: () => void; onHandHomeComplete: () => void }) {
  const { scene } = useGLTF('/models/hand.glb')
  const { viewport, size, gl } = useThree()
  const isLive = phase === 'ENTERING_OVERLAP' || phase === 'ENTERING_HAND' || phase === 'LIVE'
  const assemblyRoot = useRef<Group>(null)
  const homeTransform = useRef<{ position: Vector3; scale: number; quaternion: Quaternion } | null>(null)
  const transition = useRef<{ live: boolean; progress: number; fromPosition: Vector3; fromScale: Vector3; fromQuaternion: Quaternion; completed: boolean } | null>(null)
  const handRotationOffset = useRef(new Quaternion())
  const homeQuaternion = useMemo(() => new Quaternion().setFromEuler(new Euler(14 * Math.PI / 180, 0, Math.PI / 2 - 0.105)), [])
  const liveQuaternion = useMemo(() => new Quaternion()
    .setFromEuler(new Euler(0 * Math.PI / 180, 0, 0))
    .multiply(new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), Math.PI / 2)), [])
  const dimensions = useMemo(() => {
    scene.updateWorldMatrix(true, true)
    const bounds = new Box3().setFromObject(scene)
    const wrist = scene.getObjectByName('radius_ulna')
    const wristBone = wrist instanceof Bone ? wrist : null
    let wristRadius = 2.8
    if (wristBone) {
      const wristCenter = scene.worldToLocal(wristBone.getWorldPosition(new Vector3()))
      const radii: number[] = []
      const point = new Vector3()
      scene.traverse((object) => {
        if (!(object instanceof Mesh) || object.name !== 'Hand') return
        const position = object.geometry.getAttribute('position')
        for (let i = 0; i < position.count; i++) {
          point.fromBufferAttribute(position, i)
          object.localToWorld(point)
          scene.worldToLocal(point)
          if (Math.abs(point.y - wristCenter.y) < .65) radii.push(Math.hypot(point.x - wristCenter.x, point.z - wristCenter.z))
        }
      })
      if (radii.length > 8) {
        radii.sort((a, b) => a - b)
        wristRadius = radii[Math.floor((radii.length - 1) * .94)]
      }
    }
    return { size: bounds.getSize(new Vector3()), center: bounds.getCenter(new Vector3()), wristBone, wristRadius }
  }, [scene])
  // The GLB's long axis is Y (wrist at y≈0, fingertips toward y≈23).
  // Home uses a horizontal composition; Live uses the upright composition from the reference.
  const scale = Math.min(viewport.width * 0.62 / dimensions.size.y, viewport.height * 0.74 / dimensions.size.x) * 1.1
  const liveScale = Math.min(viewport.height * 0.62 / dimensions.size.y, viewport.width * 0.38 / dimensions.size.x)
  const shiftLeft = viewport.width * (76 / size.width)
  const yOffset = -dimensions.center.x * scale
  const homePosition = useMemo(() => new Vector3(viewport.width / 2 - viewport.width * 0.035 - shiftLeft, yOffset - viewport.height * 0.075, 0), [viewport.width, viewport.height, shiftLeft, yOffset])
  const livePosition = useMemo(() => {
    const centerOffset = dimensions.center.clone().applyAxisAngle(new Vector3(0, 1, 0), -75 * Math.PI / 180)
    centerOffset.applyQuaternion(liveQuaternion).multiplyScalar(liveScale)
    return new Vector3(-centerOffset.x - viewport.width * 0.018, -centerOffset.y - viewport.height * 0.075, -centerOffset.z)
  }, [dimensions, liveQuaternion, liveScale, viewport.height, viewport.width])
  const neutralPose = useMemo(() => {
    const bones = new Map<string, { bone: Bone; quaternion: Quaternion }>()
    scene.traverse((object) => {
      if (object instanceof Bone) bones.set(object.name, { bone: object, quaternion: object.quaternion.clone() })
    })
    return bones
  }, [scene])
  useEffect(() => {
    scene.traverse((object) => {
      if (!(object instanceof Mesh)) return
      object.castShadow = true
      object.receiveShadow = true
      if (object.name !== 'Hand') return
      const materials = Array.isArray(object.material) ? object.material : [object.material]
      for (const material of materials) {
        const skinMaterial = material as typeof material & { roughness?: number; envMapIntensity?: number }
        if (typeof skinMaterial.roughness === 'number') skinMaterial.roughness = Math.max(skinMaterial.roughness, 0.52)
        skinMaterial.envMapIntensity = 0.496
        skinMaterial.needsUpdate = true
      }
    })
    // Flex about local Z: in the current hand orientation this curls fingertips downward.
    // Always compose with the saved neutral quaternions so rerenders never accumulate offsets.
    const flex = (name: string, degrees: number) => {
      const joint = neutralPose.get(name)
      if (!joint) return
      const offset = new Quaternion().setFromAxisAngle(new Vector3(0, 0, 1), degrees * Math.PI / 180)
      joint.bone.quaternion.copy(joint.quaternion).multiply(offset)
    }
    const fingers = [
      ['index', 12, 18, 8],
      ['midd', 14, 21, 10],
      ['ring', 16, 23, 11],
      ['pinky', 19, 26, 13],
    ] as const
    for (const [name, mcp, pip, dip] of fingers) {
      flex(`${name}_meta`, mcp)
      flex(`${name}_prox`, pip)
      flex(`${name}_midd`, dip)
    }
    // Relaxed thumb: slight opposition at the base, then MCP and IP flexion.
    flex('thumb_trapez', 10)
    flex('thumb_meta', 10)
    flex('thumb_prox', 8)
  }, [neutralPose])
  useEffect(() => {
    const root = assemblyRoot.current
    if (phase === 'ENTERING_OVERLAP' || phase === 'ENTERING_HAND') handRotationOffset.current.identity()
    if (phase === 'HOME' && root) {
      handRotationOffset.current.identity()
      root.quaternion.copy(homeQuaternion)
    }
    if (phase !== 'LIVE') return

    const canvas = gl.domElement
    let pointer: { id: number; x: number; y: number } | null = null
    const onPointerDown = (event: PointerEvent) => {
      if (event.button !== 0) return
      pointer = { id: event.pointerId, x: event.clientX, y: event.clientY }
      canvas.setPointerCapture(event.pointerId)
    }
    const onPointerMove = (event: PointerEvent) => {
      const currentRoot = assemblyRoot.current
      if (!pointer || pointer.id !== event.pointerId || !currentRoot) return
      const deltaX = event.clientX - pointer.x
      const deltaY = event.clientY - pointer.y
      pointer.x = event.clientX
      pointer.y = event.clientY
      const yaw = new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), deltaX * 0.008)
      const pitch = new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), deltaY * 0.008)
      handRotationOffset.current.premultiply(yaw).premultiply(pitch)
      currentRoot.quaternion.copy(handRotationOffset.current).multiply(liveQuaternion)
    }
    const onPointerEnd = (event: PointerEvent) => {
      if (pointer?.id === event.pointerId) pointer = null
    }
    canvas.addEventListener('pointerdown', onPointerDown)
    canvas.addEventListener('pointermove', onPointerMove)
    canvas.addEventListener('pointerup', onPointerEnd)
    canvas.addEventListener('pointercancel', onPointerEnd)
    canvas.addEventListener('lostpointercapture', onPointerEnd)
    return () => {
      canvas.removeEventListener('pointerdown', onPointerDown)
      canvas.removeEventListener('pointermove', onPointerMove)
      canvas.removeEventListener('pointerup', onPointerEnd)
      canvas.removeEventListener('pointercancel', onPointerEnd)
      canvas.removeEventListener('lostpointercapture', onPointerEnd)
      pointer = null
    }
  }, [gl, homeQuaternion, liveQuaternion, phase])
  useLayoutEffect(() => {
    const root = assemblyRoot.current
    if (!root || transition.current) return
    homeTransform.current = { position: root.position.clone(), scale, quaternion: homeQuaternion.clone() }
    if (isLive) {
      root.position.copy(livePosition)
      root.scale.setScalar(liveScale)
      root.quaternion.copy(liveQuaternion)
    }
    transition.current = { live: isLive, progress: 1, fromPosition: root.position.clone(), fromScale: root.scale.clone(), fromQuaternion: root.quaternion.clone(), completed: true }
  }, [])
  useLayoutEffect(() => {
    const root = assemblyRoot.current
    if (phase === 'HOME' && root) homeTransform.current = { position: root.position.clone(), scale: root.scale.x, quaternion: homeQuaternion.clone() }
  }, [phase])
  useFrame((_, delta) => {
    const root = assemblyRoot.current
    if (!root) return
    if (!transition.current) transition.current = { live: isLive, progress: 1, fromPosition: root.position.clone(), fromScale: root.scale.clone(), fromQuaternion: root.quaternion.clone(), completed: true }
    const animation = transition.current
    if (animation.live !== isLive) {
      animation.live = isLive
      animation.progress = 0
      animation.completed = false
      animation.fromPosition.copy(root.position)
      animation.fromScale.copy(root.scale)
      animation.fromQuaternion.copy(root.quaternion)
    }
    if (animation.progress < 1 && (phase === 'ENTERING_OVERLAP' || phase === 'ENTERING_HAND' || phase === 'RETURNING_HAND')) {
      animation.progress = Math.min(1, animation.progress + delta / 1.5)
      const eased = 0.5 - Math.cos(Math.PI * animation.progress) / 2
      const savedHome = homeTransform.current
      const destination = isLive ? livePosition : savedHome?.position ?? homePosition
      const destinationScale = isLive ? liveScale : savedHome?.scale ?? scale
      const destinationQuaternion = isLive ? liveQuaternion : savedHome?.quaternion ?? homeQuaternion
      root.position.lerpVectors(animation.fromPosition, destination, eased)
      root.scale.setScalar(animation.fromScale.x + (destinationScale - animation.fromScale.x) * eased)
      root.quaternion.slerpQuaternions(animation.fromQuaternion, destinationQuaternion, eased)
      if (animation.progress >= 1 && !animation.completed) {
        animation.completed = true
        if (phase === 'ENTERING_OVERLAP' || phase === 'ENTERING_HAND') onHandLiveComplete()
        else onHandHomeComplete()
      }
    }
  })
  return <group ref={assemblyRoot} name="HandAssemblyRoot" position={homePosition} rotation={[14 * Math.PI / 180, 0, Math.PI / 2 - 0.105]} scale={scale}>
    <group name="HandSkeletonAndArm" rotation={[0, -75 * Math.PI / 180, 0]}>
      <primitive object={scene} />
      <Bracelet3D active={active} phase={phase} onSelect={onSelect} onExitComplete={onBraceletExitComplete} onReturnComplete={onBraceletReturnComplete} wristBone={dimensions.wristBone} wristRadius={dimensions.wristRadius} />
    </group>
  </group>
}

function App() {
  const [route, setRoute] = useState(() => resolveRouteIndex(window.location.pathname))
  const [phase, setPhase] = useState<SceneTransitionPhase>(route === 1 ? 'ENTERING_BRACELET' : 'HOME')
  const [selected, setSelected] = useState(route < 0 ? 1 : route)
  const [showLiveHint, setShowLiveHint] = useState(false)
  const lightFade = useRef(phase === 'LIVE' ? 0.8 : 1)
  const homeRoute = useRef(route === 1 ? -1 : route)
  const pendingHomeRoute = useRef(-1)
  const returnMode = useRef<'push' | 'pop' | 'replace'>('push')

  const commitRoute = (index: number) => {
    const destination = destinations[index]
    if (!destination) return
    window.history.pushState({ page: destination.id }, '', `/${destination.id}`)
    setRoute(index)
    setSelected(index)
  }
  const finishBraceletExit = () => {
    if (phase === 'ENTERING_BRACELET') setPhase('ENTERING_OVERLAP')
  }
  const finishHandEntry = () => {
    if (phase !== 'ENTERING_OVERLAP' && phase !== 'ENTERING_HAND') return
    if (window.location.pathname !== '/live') window.history.pushState({ page: 'live' }, '', '/live')
    setRoute(1)
    setPhase('LIVE')
  }
  const finishHandReturn = () => {
    if (phase === 'RETURNING_HAND') setPhase('RETURNING_BRACELET')
  }
  const finishBraceletReturn = () => {
    if (phase !== 'RETURNING_BRACELET') return
    const destination = pendingHomeRoute.current
    const mode = returnMode.current
    returnMode.current = 'push'
    setPhase('HOME')
    if (mode === 'pop') {
      setRoute(destination)
      setSelected(destination >= 0 ? destination : 1)
      return
    }
    const target = destination >= 0 ? destinations[destination] : null
    if (mode === 'replace') window.history.replaceState(target ? { page: target.id } : {}, '', target ? `/${target.id}` : '/')
    else if (target) window.history.pushState({ page: target.id }, '', `/${target.id}`)
    else window.history.pushState({}, '', '/')
    setRoute(destination)
    setSelected(destination >= 0 ? destination : 1)
  }
  const beginReturn = (destination = homeRoute.current, mode: 'push' | 'pop' | 'replace' = 'push') => {
    if (phase !== 'LIVE') return
    pendingHomeRoute.current = destination
    returnMode.current = mode
    setShowLiveHint(false)
    setPhase('RETURNING_HAND')
  }
  const goBack = () => {
    if (phase !== 'LIVE') return
    if (homeRoute.current >= 0) {
      window.history.back()
      return
    }
    beginReturn(-1, 'replace')
  }
  const navigate = (index: number) => {
    if (phase !== 'HOME' && phase !== 'LIVE') return
    if (phase === 'LIVE') {
      if (index !== 1) {
        setSelected(index)
        beginReturn(index)
      }
      return
    }
    if (index === 1) {
      homeRoute.current = route
      setSelected(1)
      setPhase('ENTERING_BRACELET')
      return
    }
    commitRoute(index)
  }

  useEffect(() => {
    const slug = window.location.pathname.replace(/^\/+|\/+$/g, '')
    if (slug === 'history' || slug === 'settings') {
      window.history.replaceState({}, '', '/')
    }
    setShowLiveHint(false)
    if (phase === 'ENTERING_BRACELET') {
      const handTransitionTimer = window.setTimeout(() => {
        setPhase((current) => current === 'ENTERING_BRACELET' ? 'ENTERING_OVERLAP' : current)
      }, 500)
      return () => window.clearTimeout(handTransitionTimer)
    }
    if (phase !== 'LIVE') return
    const show = window.setTimeout(() => setShowLiveHint(true), 250)
    const hide = window.setTimeout(() => setShowLiveHint(false), 3400)
    return () => { window.clearTimeout(show); window.clearTimeout(hide) }
  }, [phase])
  useEffect(() => {
    const onPopState = () => {
      const current = resolveRouteIndex(window.location.pathname)
      if (phase === 'LIVE' && current !== 1) {
        beginReturn(current, 'pop')
        return
      }
      if (phase === 'HOME' && current === 1) {
        homeRoute.current = route
        setSelected(1)
        setPhase('ENTERING_BRACELET')
        return
      }
      if (phase === 'HOME') {
        setRoute(current)
        setSelected(current >= 0 ? current : 1)
      }
    }
    window.addEventListener('popstate', onPopState)
    return () => window.removeEventListener('popstate', onPopState)
  }, [phase, route])

  return <main className="app">
    <Canvas shadows="soft" camera={{ position: [0, 0, 30], fov: 36 }} gl={{ alpha: true, antialias: true, toneMapping: ACESFilmicToneMapping, toneMappingExposure: 0.84, outputColorSpace: SRGBColorSpace }}>
      <StudioEnvironment fade={lightFade} />
      <SceneLighting phase={phase} fade={lightFade} />
      <LightShafts fade={lightFade} phase={phase} />
      <CameraTransition phase={phase} />
      <Suspense fallback={null}><HandModel active={selected} phase={phase} onSelect={navigate} onBraceletExitComplete={finishBraceletExit} onBraceletReturnComplete={finishBraceletReturn} onHandLiveComplete={finishHandEntry} onHandHomeComplete={finishHandReturn} /></Suspense>
    </Canvas>
    <header className="brand-wordmark" aria-label="NERVA">
      <span>NERVA</span>
      <i aria-hidden="true" />
    </header>
    <AnimatePresence>
      {phase === 'LIVE' && <motion.button className="back-button" onClick={goBack} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -4 }} transition={{ duration: .35 }}>
        <span aria-hidden="true">←</span> {interfaceCopy.back}
      </motion.button>}
    </AnimatePresence>
    <AnimatePresence mode="wait">{phase === 'HOME' && route >= 0 && <EditorialPage key={destinations[route].id} id={destinations[route].id} />}</AnimatePresence>
    <SectionNavigation active={phase === 'LIVE' || phase === 'ENTERING_OVERLAP' || phase === 'ENTERING_HAND' || phase === 'ENTERING_BRACELET' ? 1 : selected} onNavigate={navigate} />
    <AnimatePresence>{phase === 'LIVE' && showLiveHint && <motion.p className="live-hint" initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -5 }} transition={{ duration: .45 }}>{interfaceCopy.liveHint}</motion.p>}</AnimatePresence>
  </main>
}

export default App

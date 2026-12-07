// Interactive 3D model of the plant. Static page, three.js vendored in ./vendor, no build step.
// Nodes of plant.glb are found through glTF extras (userData.eq / shell / ctx / circuit), never through names.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/addons/loaders/DRACOLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

// Phones and tablets get a lighter model and no shadows: the full one makes mobile GPUs lose the WebGL context.
// ?lite=1 or ?full=1 force a version.
const QUERY = new URLSearchParams(location.search);
const LITE = QUERY.has('lite') || (!QUERY.has('full') && (
  window.matchMedia('(pointer: coarse)').matches ||
  Math.min(screen.width, screen.height) < 720 ||
  (navigator.deviceMemory !== undefined && navigator.deviceMemory <= 4)));
const GLB_URL = LITE ? './plant-lite.glb' : './plant.glb';
const CARDS_URL = './equipment.json';
const DRACO_PATH = './vendor/three/examples/jsm/libs/draco/gltf/';

const BG = '#0A0E14';
const FALLBACK_CIRCUITS = {
  primary: { name: 'Primary circuit', color: '#F08A4B' },
  secondary: { name: 'Secondary circuit', color: '#E9C46A' },
  cooling: { name: 'Cooling circuit', color: '#5BC0C8' },
  site: { name: 'Buildings and grid', color: '#9AA7B6' },
};

const HOVER_TINT = 0.25;
const SELECT_TINT = 0.4;
const CIRCUIT_TINT = 0.3;
const GHOST_OPACITY = 0.12;
const GHOST_COLOR = new THREE.Color('#8793A3');
const MOVE_SECONDS = 0.8;
const HOME_AZIMUTH = 36; // degrees from +Z towards +X, default side of the aerial view
const FIT_IDS = ['containment', 'turbine_hall', 'cooling_tower', 'auxiliary_buildings'];

const $ = (id) => document.getElementById(id);
const stats = (window.viewerStats = { firstRenderMs: null, triangles: 0, drawCalls: 0, equipment: 0, shells: 0, ctx: 0 });

// ---------------------------------------------------------------- small helpers

const prettyName = (id) => {
  const s = id.replace(/_/g, ' ');
  return s.charAt(0).toUpperCase() + s.slice(1);
};
const easeInOut = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
const nextFrame = () => new Promise((resolve) => requestAnimationFrame(() => resolve()));

function showFatal(message) {
  if (message) $('fatal-text').textContent = message;
  $('loading').classList.add('done');
  $('fatal').hidden = false;
}

function webglAvailable() {
  try {
    const c = document.createElement('canvas');
    return Boolean(c.getContext('webgl2') || c.getContext('webgl'));
  } catch (e) {
    return false;
  }
}

// ---------------------------------------------------------------- loading

function setProgress(loaded, total) {
  const bar = $('loading-bar');
  const mb = (loaded / 1048576).toFixed(1);
  if (total > 0) {
    bar.classList.remove('indeterminate');
    $('loading-fill').style.width = `${Math.min(100, (loaded / total) * 100).toFixed(1)}%`;
    $('loading-text').textContent = `Loading the plant, ${mb} of ${(total / 1048576).toFixed(1)} MB`;
  } else {
    bar.classList.add('indeterminate');
    $('loading-text').textContent = `Loading the plant, ${mb} MB`;
  }
}

function loadGlb(renderer) {
  const draco = new DRACOLoader();
  draco.setDecoderPath(DRACO_PATH);
  const loader = new GLTFLoader();
  loader.setDRACOLoader(draco);
  return new Promise((resolve, reject) => {
    loader.load(
      GLB_URL,
      (gltf) => {
        draco.dispose();
        resolve(gltf);
      },
      (ev) => setProgress(ev.loaded, ev.lengthComputable ? ev.total : 0),
      (err) => reject(err),
    );
  });
}

async function loadCards() {
  try {
    const res = await fetch(CARDS_URL);
    if (!res.ok) throw new Error(String(res.status));
    return await res.json();
  } catch (e) {
    return null; // cards are optional: the viewer then shows names only
  }
}

// ---------------------------------------------------------------- main

async function main() {
  if (!webglAvailable()) {
    showFatal();
    return;
  }
  const canvas = $('scene');
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: LITE ? 'default' : 'high-performance' });
  } catch (e) {
    showFatal();
    return;
  }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, LITE ? 1.5 : 2));
  renderer.setSize(window.innerWidth, window.innerHeight, false);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.0;
  renderer.setClearColor(BG);
  renderer.shadowMap.enabled = !LITE;
  renderer.shadowMap.type = THREE.PCFShadowMap; // PCFSoftShadowMap was removed in r18x, PCF is soft there
  renderer.shadowMap.autoUpdate = false; // the scene is static: shadows are redrawn on demand only

  // A lost context (GPU out of memory) used to freeze the page: say so and point to the film instead.
  canvas.addEventListener('webglcontextlost', (e) => {
    e.preventDefault();
    showFatal('Your device ran out of graphics memory while drawing the plant. The film shows the same model.');
  });

  setProgress(0, 0);
  const cardsPromise = loadCards();
  let gltf;
  try {
    gltf = await loadGlb(renderer);
  } catch (e) {
    console.error('plant.glb could not be loaded', e);
    showFatal('The 3D model could not be loaded. Please try again later.');
    return;
  }
  $('loading-text').textContent = 'Preparing the scene';
  $('loading-bar').classList.add('indeterminate');
  await nextFrame();
  const cardsDoc = await cardsPromise;

  const viewer = new Viewer(renderer, gltf.scene, cardsDoc);
  viewer.start();
  $('loading').classList.add('done');
}

// ---------------------------------------------------------------- viewer

class Viewer {
  constructor(renderer, root, cardsDoc) {
    this.renderer = renderer;
    this.canvas = renderer.domElement;
    this.root = root;

    this.circuits = { ...FALLBACK_CIRCUITS };
    this.cards = new Map();
    if (cardsDoc && typeof cardsDoc === 'object') {
      for (const [key, c] of Object.entries(cardsDoc.circuits || {})) {
        if (c && c.color) this.circuits[key] = { name: c.name || FALLBACK_CIRCUITS[key]?.name || prettyName(key), color: c.color };
      }
      for (const e of cardsDoc.equipment || []) if (e && e.id) this.cards.set(e.id, e);
    }

    this.eqs = new Map(); // id -> { id, circuit, parts[], meshes[], materials[], key }
    this.shellRoots = [];
    this.occluders = [];
    this.ctxRoots = [];
    this.meshEq = new WeakMap();
    this.baseMat = new WeakMap();

    this.state = { open: false, circuit: null, hover: null, selected: null };
    this.anim = null;
    this.view = { x: 0, y: 0 };
    this.dirty = true;
    this.running = false;
    this.settle = 0;
    this.pickables = [];
    this.raycaster = new THREE.Raycaster();
    this.pointer = { x: 0, y: 0, pending: false, down: null, multi: false, touches: new Set() };
    this.mobileQuery = window.matchMedia('(max-width: 720px)');

    this.buildScene();
    this.classify(root);
    this.measure();
    this.buildCamera();
    this.buildControls();
    this.bindUi();
    this.refreshPickables();
  }

  // ---- scene

  buildScene() {
    const scene = (this.scene = new THREE.Scene());
    scene.background = new THREE.Color(BG);

    scene.add(new THREE.HemisphereLight(0xcfdcec, 0x3a3631, 1.1));
    const sun = (this.sun = new THREE.DirectionalLight(0xffefd9, 2.4));
    scene.add(sun, sun.target);
    sun.castShadow = !LITE;
    const narrow = window.innerWidth < 720 || (window.devicePixelRatio || 1) < 1.5;
    sun.shadow.mapSize.set(narrow ? 2048 : 4096, narrow ? 2048 : 4096);
    sun.shadow.bias = -0.0004;
    sun.shadow.normalBias = 0.35;
    sun.shadow.radius = 2;

    const pmrem = new THREE.PMREMGenerator(this.renderer);
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environmentIntensity = 0.35;
    pmrem.dispose();

    scene.add(this.root);
  }

  // Find equipment, shell and context roots through extras, then give each equipment its own materials.
  classify(root) {
    root.updateMatrixWorld(true);
    const visit = (obj) => {
      const ud = obj.userData || {};
      if (ud.shell) {
        this.shellRoots.push(obj);
        this.attach(ud.eq, obj, ud.circuit, true);
      } else if (ud.eq) {
        this.attach(ud.eq, obj, ud.circuit, false);
      } else if (ud.ctx) {
        this.ctxRoots.push(obj);
        if (ud.ctx === 'ground') this.pushBack(obj); // the ground lies under apron and roads: avoid z-fighting
        const flat = ['ground', 'apron', 'roads', 'tracks', 'aviation_lights'].includes(ud.ctx);
        const occludes = ['ground', 'apron', 'roads', 'tracks'].includes(ud.ctx);
        obj.traverse((o) => {
          if (!o.isMesh) return;
          if (occludes) this.occluders.push(o);
          o.receiveShadow = true;
          o.castShadow = !flat;
        });
      } else {
        for (const child of obj.children) visit(child);
        return;
      }
    };
    for (const child of root.children) visit(child);

    let tris = 0;
    root.traverse((o) => {
      if (o.isMesh) {
        o.matrixAutoUpdate = false;
        const idx = o.geometry.index;
        tris += (idx ? idx.count : o.geometry.attributes.position.count) / 3;
      }
    });
    stats.triangles = Math.round(tris);
    stats.equipment = [...this.eqs.values()].filter((e) => e.parts.some((p) => !p.userData.shell)).length;
    stats.shells = this.shellRoots.length;
    stats.ctx = this.ctxRoots.length;
  }

  pushBack(obj) {
    obj.traverse((o) => {
      if (!o.isMesh) return;
      for (const m of Array.isArray(o.material) ? o.material : [o.material]) {
        m.polygonOffset = true;
        m.polygonOffsetFactor = 2;
        m.polygonOffsetUnits = 4;
      }
    });
  }

  attach(id, obj, circuit, isShell) {
    if (!id) return;
    let eq = this.eqs.get(id);
    if (!eq) {
      eq = { id, circuit: null, parts: [], meshes: [], materials: [], cloneByMat: new Map(), key: '' };
      this.eqs.set(id, eq);
    }
    if (circuit && !eq.circuit) eq.circuit = circuit;
    eq.parts.push(obj);
    obj.traverse((o) => {
      if (!o.isMesh) return;
      this.meshEq.set(o, { id, shell: isShell, root: obj });
      eq.meshes.push(o);
      const mats = Array.isArray(o.material) ? o.material : [o.material];
      o.userData.castBase = !mats.some((m) => m.transparent); // glass does not cast a shadow
      o.castShadow = o.userData.castBase;
      o.receiveShadow = true;
      const swap = (m) => {
        let clone = eq.cloneByMat.get(m);
        if (!clone) {
          clone = m.clone();
          eq.cloneByMat.set(m, clone);
          eq.materials.push(clone);
          this.baseMat.set(clone, {
            color: clone.color ? clone.color.clone() : null,
            emissive: clone.emissive ? clone.emissive.clone().multiplyScalar(clone.emissiveIntensity ?? 1) : null,
            opacity: clone.opacity,
            transparent: clone.transparent,
            depthWrite: clone.depthWrite,
          });
        }
        return clone;
      };
      o.material = Array.isArray(o.material) ? o.material.map(swap) : swap(o.material);
    });
  }

  circuitOf(id) {
    const eq = this.eqs.get(id);
    return (eq && eq.circuit) || this.cards.get(id)?.circuit || 'site';
  }

  colorOf(circuit) {
    return new THREE.Color((this.circuits[circuit] || this.circuits.site).color);
  }

  nameOf(id) {
    return this.cards.get(id)?.name || prettyName(id);
  }

  // Ground level at the middle of the site, found with a ray cast down on the ground context.
  findGrade() {
    const meshes = [];
    for (const root of this.ctxRoots) {
      if (root.userData.ctx !== 'ground') continue;
      root.traverse((o) => {
        if (o.isMesh) meshes.push(o);
      });
    }
    if (!meshes.length) return 0;
    const box = new THREE.Box3();
    for (const root of this.ctxRoots) if (root.userData.ctx === 'ground') box.expandByObject(root);
    const centre = box.getCenter(new THREE.Vector3());
    const ray = new THREE.Raycaster(new THREE.Vector3(centre.x, box.max.y + 100, centre.z), new THREE.Vector3(0, -1, 0));
    const hit = ray.intersectObjects(meshes, false)[0];
    return hit ? hit.point.y : box.max.y;
  }

  // Bounds of the plant (without context) and of the main buildings, used for camera and clamps.
  measure() {
    const all = new THREE.Box3();
    const fit = new THREE.Box3();
    this.grade = this.findGrade();
    for (const eq of this.eqs.values()) {
      for (const part of eq.parts) {
        const b = new THREE.Box3().setFromObject(part);
        if (b.isEmpty()) continue;
        all.union(b);
        if (FIT_IDS.includes(eq.id)) fit.union(b);
      }
      // ease target: the meshes above grade only (buried conduits would pull it off the machine), else all of them
      const solid = eq.parts.filter((p) => !p.userData.shell);
      const meshBoxes = [];
      for (const part of solid.length ? solid : eq.parts) {
        part.traverse((o) => {
          if (o.isMesh) meshBoxes.push(new THREE.Box3().setFromObject(o));
        });
      }
      const above = meshBoxes.filter((b) => !b.isEmpty() && b.max.y > this.grade + 0.5);
      eq.box = new THREE.Box3();
      for (const b of above.length ? above : meshBoxes) if (!b.isEmpty()) eq.box.union(b);
    }
    if (all.isEmpty()) all.set(new THREE.Vector3(-300, 0, -300), new THREE.Vector3(300, 150, 300));
    this.allBox = all;
    this.fitBox = fit.isEmpty() ? all.clone() : fit;
    const sphere = this.allBox.getBoundingSphere(new THREE.Sphere());
    this.siteRadius = sphere.radius;
    this.siteCenter = sphere.center;
  }

  // Aerial three-quarter view that frames the main buildings. The azimuth is chosen (within 90 degrees of a default
  // one) so that the plant fills the screen best, whatever its aspect: a wide site turns along tall phone screens.
  computeHome() {
    const box = this.fitBox;
    const size = box.getSize(new THREE.Vector3());
    const target = box.getCenter(new THREE.Vector3());
    target.y = Math.max(box.min.y, 0) + size.y * 0.25;

    // corners of each building's own box (tighter than the corners of their union)
    const corners = [];
    for (const eq of this.eqs.values()) {
      if (!FIT_IDS.includes(eq.id)) continue;
      for (const part of eq.parts) {
        const b = new THREE.Box3().setFromObject(part);
        if (b.isEmpty()) continue;
        for (const x of [b.min.x, b.max.x]) for (const y of [b.min.y, b.max.y]) for (const z of [b.min.z, b.max.z]) corners.push(new THREE.Vector3(x, y, z));
      }
    }
    if (!corners.length) {
      for (const x of [box.min.x, box.max.x]) for (const y of [box.min.y, box.max.y]) for (const z of [box.min.z, box.max.z]) corners.push(new THREE.Vector3(x, y, z));
    }
    const cam = this.camera.clone();
    cam.clearViewOffset();
    cam.near = 0.1;
    cam.far = 1e6;
    const margin = this.camera.aspect < 0.8 ? 0.95 : 0.9; // keep a free band around the plant

    const fitDistance = (dir) => {
      let lo = 1;
      let hi = size.length() * 20;
      for (let i = 0; i < 36; i++) {
        const mid = (lo + hi) / 2;
        cam.position.copy(target).addScaledVector(dir, mid);
        cam.lookAt(target);
        cam.updateMatrixWorld(true);
        cam.updateProjectionMatrix();
        const fits = corners.every((c) => {
          const p = c.clone().project(cam);
          return Math.abs(p.x) <= margin && Math.abs(p.y) <= margin && p.z < 1;
        });
        if (fits) hi = mid;
        else lo = mid;
      }
      return hi;
    };

    const elevation = THREE.MathUtils.degToRad(this.camera.aspect < 0.8 ? 42 : 30);
    const candidates = [];
    for (let k = -6; k <= 6; k++) {
      const az = THREE.MathUtils.degToRad(HOME_AZIMUTH + k * 15);
      const dir = new THREE.Vector3(Math.cos(elevation) * Math.sin(az), Math.sin(elevation), Math.cos(elevation) * Math.cos(az));
      candidates.push({ k, dir, dist: fitDistance(dir) });
    }
    const best = Math.min(...candidates.map((c) => c.dist));
    const pick = candidates.filter((c) => c.dist <= best * 1.04).sort((p, q) => Math.abs(p.k) - Math.abs(q.k))[0];
    return { target, position: target.clone().addScaledVector(pick.dir, pick.dist), dist: pick.dist };
  }

  buildCamera() {
    const w = window.innerWidth;
    const h = window.innerHeight;
    const r = this.siteRadius;
    this.camera = new THREE.PerspectiveCamera(35, w / h, Math.max(1, r * 0.003), r * 15);
    const home = this.computeHome();
    this.camera.position.copy(home.position);
    this.camera.lookAt(home.target);
    this.homeDist = home.dist;
    this.homeTarget = home.target;
    this.scene.fog = new THREE.Fog(BG, 1, 2);

    this.fitLight();
    this.updateDepth();
  }

  // Static shadow camera fitted to the main buildings (containment to tower).
  fitLight() {
    const sun = this.sun;
    const box = this.fitBox;
    const center = box.getCenter(new THREE.Vector3());
    const radius = box.getSize(new THREE.Vector3()).length() / 2;
    const dir = new THREE.Vector3(0.9, 1.4, 0.5).normalize();
    sun.position.copy(center).addScaledVector(dir, radius * 2);
    sun.target.position.copy(center);
    sun.updateMatrixWorld(true);
    sun.target.updateMatrixWorld(true);
    const cam = sun.shadow.camera;
    cam.position.copy(sun.position);
    cam.lookAt(center);
    cam.updateMatrixWorld(true);
    const lightBox = new THREE.Box3();
    for (const x of [box.min.x, box.max.x]) for (const y of [box.min.y, box.max.y]) for (const z of [box.min.z, box.max.z]) {
      lightBox.expandByPoint(new THREE.Vector3(x, y, z).applyMatrix4(cam.matrixWorldInverse));
    }
    cam.left = lightBox.min.x - 5;
    cam.right = lightBox.max.x + 5;
    cam.bottom = lightBox.min.y - 5;
    cam.top = lightBox.max.y + 5;
    cam.near = Math.max(0.5, -lightBox.max.z - 20);
    cam.far = -lightBox.min.z + 20;
    cam.updateProjectionMatrix();
  }

  // Fog and clipping planes follow the camera distance: the far ground fades into the background and the depth
  // buffer keeps its precision against z-fighting.
  updateDepth() {
    const d = this.camera.position.distanceTo(this.controls ? this.controls.target : this.homeTarget);
    this.scene.fog.near = d * 1.2;
    this.scene.fog.far = d * 3.0;
    const near = Math.max(0.5, d * 0.02);
    const far = d * 8;
    if (Math.abs(near - this.camera.near) > near * 0.02 || Math.abs(far - this.camera.far) > far * 0.02) {
      this.camera.near = near;
      this.camera.far = far;
      this.camera.updateProjectionMatrix();
    }
  }

  buildControls() {
    const c = (this.controls = new OrbitControls(this.camera, this.canvas));
    c.enableDamping = true;
    c.dampingFactor = 0.08;
    c.rotateSpeed = 0.7;
    c.zoomSpeed = 0.9;
    c.screenSpacePanning = true;
    c.minDistance = 6;
    c.maxDistance = Math.max(this.homeDist * 2.4, this.siteRadius * 3);
    c.maxPolarAngle = Math.PI * 0.485; // never below the ground
    c.target.copy(this.computeHome().target);
    c.update();

    const pad = this.siteRadius * 0.25;
    this.targetBox = new THREE.Box3(
      new THREE.Vector3(this.allBox.min.x - pad, this.grade, this.allBox.min.z - pad),
      new THREE.Vector3(this.allBox.max.x + pad, this.allBox.max.y, this.allBox.max.z + pad),
    );
    c.addEventListener('start', () => {
      if (this.anim) {
        // the user takes over: the target ease stops where it is, the card offset jumps to its final value
        this.view = { ...this.anim.toView };
        this.applyViewOffset();
        this.anim = null;
      }
      this.setHover(null);
      this.requestRender(true);
    });
    c.addEventListener('change', () => this.requestRender());
  }

  // ---- render loop (on demand)

  requestRender(keepRunning = false) {
    this.dirty = true;
    if (keepRunning) this.settle = 2;
    if (!this.running) {
      this.running = true;
      requestAnimationFrame((t) => this.frame(t));
    }
  }

  frame(now) {
    this.running = false;
    let moving = false;

    if (this.anim) {
      const a = this.anim;
      const k = Math.min(1, (now - a.t0) / (MOVE_SECONDS * 1000));
      const e = easeInOut(k);
      this.camera.position.lerpVectors(a.fromPos, a.toPos, e);
      this.controls.target.lerpVectors(a.fromTarget, a.toTarget, e);
      this.view.x = a.fromView.x + (a.toView.x - a.fromView.x) * e;
      this.view.y = a.fromView.y + (a.toView.y - a.fromView.y) * e;
      this.applyViewOffset();
      if (k >= 1) this.anim = null;
      moving = true;
    }

    const changed = this.controls.update();
    this.clampTarget();
    if (changed || moving) {
      this.settle = 3;
      this.dirty = true;
    }

    if (this.dirty) {
      this.updateDepth();
      this.renderer.render(this.scene, this.camera);
      this.dirty = false;
      if (stats.firstRenderMs === null) this.onFirstRender();
    }

    if (this.anim || changed || this.settle > 0) {
      this.settle = Math.max(0, this.settle - 1);
      this.running = true;
      requestAnimationFrame((t) => this.frame(t));
    }
  }

  onFirstRender() {
    stats.firstRenderMs = Math.round(performance.now());
    stats.drawCalls = this.renderer.info.render.calls;
    console.info(`first render after ${stats.firstRenderMs} ms, ${stats.triangles} triangles, ${stats.drawCalls} draw calls`);
    $('toolbar').hidden = false;
    document.documentElement.dataset.ready = 'true';
  }

  clampTarget() {
    const t = this.controls.target;
    const before = t.clone();
    t.clamp(this.targetBox.min, this.targetBox.max);
    let moved = !before.equals(t);
    if (moved) this.camera.position.add(t.clone().sub(before));
    const minY = this.grade + 2; // the camera never goes under the ground
    if (this.camera.position.y < minY) {
      this.camera.position.y = minY;
      moved = true;
    }
    if (moved) this.controls.update();
  }

  // ---- camera moves

  moveTo(target, position, view) {
    this.anim = {
      t0: performance.now(),
      fromPos: this.camera.position.clone(),
      toPos: position,
      fromTarget: this.controls.target.clone(),
      toTarget: target,
      fromView: { ...this.view },
      toView: view || { ...this.view },
    };
    this.requestRender(true);
  }

  focusOn(id) {
    const eq = this.eqs.get(id);
    if (!eq || eq.box.isEmpty()) return;
    const target = eq.box.getCenter(new THREE.Vector3());
    // translate the camera by the same offset: the orbit center changes, the distance does not
    const position = this.camera.position.clone().add(target.clone().sub(this.controls.target));
    this.moveTo(target, position, this.targetViewOffset(true));
  }

  resetView() {
    const home = this.computeHome();
    this.moveTo(home.target, home.position, this.targetViewOffset(Boolean(this.state.selected)));
  }

  // The card hides part of the canvas: shift the projection so the orbit target stays in the free area.
  targetViewOffset(cardOpen) {
    if (!cardOpen) return { x: 0, y: 0 };
    if (this.mobileQuery.matches) return { x: 0, y: Math.round($('card').offsetHeight / 2) };
    return { x: Math.round(($('card').offsetWidth + 32) / 2), y: 0 };
  }

  applyViewOffset() {
    const w = window.innerWidth;
    const h = window.innerHeight;
    if (Math.abs(this.view.x) < 0.5 && Math.abs(this.view.y) < 0.5) {
      this.camera.clearViewOffset();
    } else {
      this.camera.setViewOffset(w, h, this.view.x, this.view.y, w, h);
    }
  }

  // ---- state and materials

  setOpen(open) {
    this.state.open = open;
    for (const root of this.shellRoots) root.visible = !open;
    $('btn-open').setAttribute('aria-pressed', String(open));
    $('btn-open').textContent = open ? 'Close the buildings' : 'Open the buildings';
    this.applyAll();
  }

  setCircuit(circuit) {
    this.state.circuit = this.state.circuit === circuit ? null : circuit;
    for (const chip of document.querySelectorAll('.chip')) {
      chip.setAttribute('aria-pressed', String(chip.dataset.circuit === this.state.circuit));
    }
    if (this.state.circuit) this.setOpen(true);
    else this.applyAll();
    const sel = this.state.selected;
    if (this.state.circuit && sel && this.circuitOf(sel) !== this.state.circuit) this.select(null);
  }

  isGhost(id) {
    return Boolean(this.state.circuit) && this.circuitOf(id) !== this.state.circuit;
  }

  applyAll() {
    this.renderer.shadowMap.needsUpdate = true;
    for (const eq of this.eqs.values()) this.applyEq(eq);
    this.refreshPickables();
    this.requestRender();
  }

  applyEq(eq) {
    const s = this.state;
    const ghost = this.isGhost(eq.id);
    let tint = 0;
    if (!ghost) {
      if (s.circuit && this.circuitOf(eq.id) === s.circuit) tint = CIRCUIT_TINT;
      if (s.hover === eq.id) tint = Math.max(tint, HOVER_TINT);
      if (s.selected === eq.id) tint = Math.max(tint, SELECT_TINT);
    }
    const key = `${ghost ? 'g' : 'n'}${tint}`;
    if (key === eq.key) return;
    eq.key = key;

    const tintColor = this.colorOf(this.circuitOf(eq.id));
    for (const m of eq.materials) {
      const base = this.baseMat.get(m);
      const wasTransparent = m.transparent;
      if (ghost) {
        if (base.color) m.color.copy(base.color).lerp(GHOST_COLOR, 0.65);
        if (m.emissive) {
          m.emissive.setScalar(0);
          m.emissiveIntensity = 1;
        }
        m.opacity = Math.min(base.opacity, GHOST_OPACITY);
        m.transparent = true;
        m.depthWrite = false;
      } else {
        if (base.color) m.color.copy(base.color);
        if (m.emissive) {
          m.emissive.setRGB(base.emissive.r + tintColor.r * tint, base.emissive.g + tintColor.g * tint, base.emissive.b + tintColor.b * tint);
          m.emissiveIntensity = 1;
        }
        m.opacity = base.opacity;
        m.transparent = base.transparent;
        m.depthWrite = base.depthWrite;
      }
      if (m.transparent !== wasTransparent) m.needsUpdate = true; // the OPAQUE shader define changes
    }
    for (const mesh of eq.meshes) mesh.castShadow = !ghost && mesh.userData.castBase;
  }

  refreshPickables() {
    const list = [];
    for (const eq of this.eqs.values()) {
      if (this.isGhost(eq.id)) continue;
      for (const part of eq.parts) {
        if (this.state.open && part.userData.shell) continue;
        part.traverse((o) => {
          if (o.isMesh) list.push(o);
        });
      }
    }
    this.pickables = list;
  }

  // ---- picking

  pick(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    const ndc = new THREE.Vector2(((clientX - rect.left) / rect.width) * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1);
    this.raycaster.setFromCamera(ndc, this.camera);
    // the ground, apron and roads hide what lies under them: the nearest hit decides
    const hits = this.raycaster.intersectObjects(this.pickables.concat(this.occluders), false);
    const info = hits.length ? this.meshEq.get(hits[0].object) : null;
    return info ? info.id : null;
  }

  setHover(id, clientX, clientY) {
    const label = $('label');
    if (id !== this.state.hover) {
      const prev = this.state.hover;
      this.state.hover = id;
      this.canvas.classList.toggle('pointer', Boolean(id));
      for (const key of [prev, id]) {
        const eq = key && this.eqs.get(key);
        if (eq) this.applyEq(eq);
      }
      this.requestRender();
      if (id) label.textContent = this.nameOf(id);
      label.hidden = !id;
    }
    if (id) {
      const x = Math.min(clientX + 14, window.innerWidth - label.offsetWidth - 8);
      label.style.transform = `translate(${Math.max(8, x)}px, ${clientY + 16}px)`;
    }
  }

  select(id) {
    const prev = this.state.selected;
    this.setHover(null);
    if (prev === id) return;
    this.state.selected = id;
    for (const key of [prev, id]) {
      const eq = key && this.eqs.get(key);
      if (eq) this.applyEq(eq);
    }
    if (id) {
      this.openCard(id);
      this.focusOn(id);
    } else {
      this.closeCard();
      this.moveTo(this.controls.target.clone(), this.camera.position.clone(), { x: 0, y: 0 });
    }
    this.requestRender();
  }

  // ---- card

  openCard(id) {
    const data = this.cards.get(id);
    const circuit = this.circuitOf(id);
    const info = this.circuits[circuit] || this.circuits.site;
    $('card-dot').style.background = info.color;
    $('card-circuit').textContent = info.name;
    $('card-title').textContent = this.nameOf(id);
    $('card-blurb').textContent = (data && data.blurb) || '';
    const list = $('card-numbers');
    list.replaceChildren();
    for (const n of (data && data.numbers) || []) {
      const li = document.createElement('li');
      const value = document.createElement('span');
      value.className = 'value';
      value.textContent = n.value;
      const what = document.createElement('span');
      what.className = 'what';
      what.textContent = n.label;
      li.append(value, what);
      list.append(li);
    }
    $('card-source').textContent = data && data.source ? `Source: ${data.source}` : '';
    const card = $('card');
    card.classList.add('open');
    card.setAttribute('aria-hidden', 'false');
    card.inert = false;
    $('card-close').tabIndex = 0;
    card.scrollTop = 0;
    this.layoutForCard(true);
  }

  closeCard() {
    const card = $('card');
    card.classList.remove('open');
    if (card.contains(document.activeElement)) this.canvas.focus({ preventScroll: true });
    card.setAttribute('aria-hidden', 'true');
    card.inert = true;
    $('card-close').tabIndex = -1;
    this.layoutForCard(false);
  }

  // Keep the toolbar clear of the card, whatever the layout.
  layoutForCard(open) {
    const root = document.documentElement.style;
    if (this.mobileQuery.matches) {
      root.setProperty('--sheet-h', open ? `${$('card').offsetHeight}px` : '0px');
      root.setProperty('--inset-right', '0px');
    } else {
      root.setProperty('--sheet-h', '0px');
      root.setProperty('--inset-right', open ? `${$('card').offsetWidth + 16}px` : '0px');
    }
  }

  // ---- DOM events

  bindUi() {
    $('btn-open').addEventListener('click', () => this.setOpen(!this.state.open));
    for (const chip of document.querySelectorAll('.chip')) {
      chip.addEventListener('click', () => this.setCircuit(chip.dataset.circuit));
    }
    $('btn-reset').addEventListener('click', () => this.resetView());
    $('card-close').addEventListener('click', () => this.select(null));
    window.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && this.state.selected) this.select(null);
    });

    const c = this.canvas;
    c.addEventListener('pointerdown', (e) => {
      this.pointer.touches.add(e.pointerId);
      if (this.pointer.touches.size > 1) this.pointer.multi = true;
      if (this.pointer.touches.size === 1) {
        this.pointer.multi = false;
        this.pointer.down = e.button === 0 ? { x: e.clientX, y: e.clientY, t: performance.now() } : null;
      }
      this.setHover(null);
    });
    const end = (e) => {
      this.pointer.touches.delete(e.pointerId);
      const d = this.pointer.down;
      if (e.type === 'pointerup' && d && !this.pointer.multi && this.pointer.touches.size === 0) {
        const moved = Math.hypot(e.clientX - d.x, e.clientY - d.y);
        if (moved < 6 && performance.now() - d.t < 600) this.select(this.pick(e.clientX, e.clientY));
      }
      if (this.pointer.touches.size === 0) this.pointer.down = null;
    };
    c.addEventListener('pointerup', end);
    c.addEventListener('pointercancel', end);
    c.addEventListener('pointermove', (e) => {
      this.pointer.inside = true;
      if (e.pointerType !== 'mouse' || e.buttons !== 0 || this.anim) return;
      this.pointer.x = e.clientX;
      this.pointer.y = e.clientY;
      if (this.pointer.pending) return;
      this.pointer.pending = true;
      setTimeout(() => {
        this.pointer.pending = false;
        if (this.anim || this.pointer.down || !this.pointer.inside) return;
        this.setHover(this.pick(this.pointer.x, this.pointer.y), this.pointer.x, this.pointer.y);
      }, 40);
    });
    c.addEventListener('pointerleave', () => {
      this.pointer.inside = false;
      this.setHover(null);
    });
    c.addEventListener('wheel', () => this.setHover(null), { passive: true });

    window.addEventListener('resize', () => this.onResize());
    this.mobileQuery.addEventListener('change', () => this.onResize());
  }

  onResize() {
    const w = window.innerWidth;
    const h = window.innerHeight;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    if (this.state.selected) {
      this.view = this.targetViewOffset(true);
      this.layoutForCard(true);
    }
    this.applyViewOffset();
    this.requestRender();
  }

  start() {
    this.renderer.shadowMap.needsUpdate = true;
    this.onResize(); // the window may have changed size during the load
    this.requestRender(true);
    window.viewer = this; // handy for debugging and tests
  }
}

main().catch((err) => {
  console.error(err);
  showFatal('Something went wrong while starting the 3D view.');
});

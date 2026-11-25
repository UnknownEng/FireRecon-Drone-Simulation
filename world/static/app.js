/* 3D world, 100% free data: CesiumJS + AWS Terrain Tiles (real elevation) + Esri World Imagery +
 * OpenStreetMap buildings + trees placed on real tree canopy (optional: Google Photorealistic 3D Tiles).
 * Renders the drone from ArduPilot SITL truth, the wildfire (flames, smoke, burn scar), the RPi5's
 * measured perimeter, and a second "Pi camera" view that is streamed back to the brain as JPEG. */
(async function () {
  const $ = (id) => document.getElementById(id);
  const cfg = await (await fetch('/api/config')).json();
  const C = Cesium;
  if (cfg.cesium_ion_token) C.Ion.defaultAccessToken = cfg.cesium_ion_token;

  const HOME = cfg.home;
  // Google Photorealistic 3D Tiles: via a Google key, or FREE via a Cesium ion Community token (ion asset 2275207)
  const useGoogle = !!cfg.google_maps_api_key || !!cfg.cesium_ion_token;
  const deg = C.Math.toRadians;

  // ------------------------------------------------------------------ free terrain (AWS Terrarium via local proxy)
  const demCache = new Map();
  function demTile(z, x, y) {
    const k = `${z}/${x}/${y}`;
    if (!demCache.has(k)) {
      demCache.set(k, fetch(`/tiles/terrain/${k}.png`).then(r => r.ok ? r.blob() : null).then(async b => {
        if (!b) return null;
        const bmp = await createImageBitmap(b);
        const cv = new OffscreenCanvas(256, 256), g = cv.getContext('2d');
        g.drawImage(bmp, 0, 0);
        const d = g.getImageData(0, 0, 256, 256).data, h = new Float32Array(65536);
        for (let i = 0; i < 65536; i++) h[i] = d[4 * i] * 256 + d[4 * i + 1] + d[4 * i + 2] / 256 - 32768;
        return h;
      }).catch(() => null));
      if (demCache.size > 600) demCache.delete(demCache.keys().next().value);
    }
    return demCache.get(k);
  }
  function makeTerrain() {
    const W = 33;
    return new C.CustomHeightmapTerrainProvider({
      width: W, height: W, tilingScheme: new C.WebMercatorTilingScheme(),
      callback: async (x, y, level) => {
        const z = Math.min(level, 15), sub = 2 ** (level - z);
        const h = await demTile(z, Math.floor(x / sub), Math.floor(y / sub));
        const out = new Float32Array(W * W);
        if (!h) return out;
        const ox = x % sub, oy = y % sub;
        for (let j = 0; j < W; j++) for (let i = 0; i < W; i++) {
          const px = ((ox + i / (W - 1)) / sub) * 255, py = ((oy + j / (W - 1)) / sub) * 255;
          const x0 = Math.floor(px), y0 = Math.floor(py), x1 = Math.min(255, x0 + 1), y1 = Math.min(255, y0 + 1);
          const fx = px - x0, fy = py - y0;
          out[j * W + i] = (h[y0 * 256 + x0] * (1 - fx) + h[y0 * 256 + x1] * fx) * (1 - fy) +
                           (h[y1 * 256 + x0] * (1 - fx) + h[y1 * 256 + x1] * fx) * fy;
        }
        return out;
      },
    });
  }

  // ------------------------------------------------------------------ viewers
  function makeViewer(el, opts) {
    const base = new C.ImageryLayer(new C.UrlTemplateImageryProvider({
      url: 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
      maximumLevel: 19, credit: 'Esri, Maxar, Earthstar Geographics'
    }));
    const v = new C.Viewer(el, Object.assign({
      baseLayer: useGoogle ? false : base,
      terrainProvider: useGoogle ? undefined : makeTerrain(),
      animation: false, timeline: false, baseLayerPicker: false, geocoder: false, homeButton: false,
      sceneModePicker: false, navigationHelpButton: false, infoBox: false, selectionIndicator: false,
      fullscreenButton: false, requestRenderMode: false, msaaSamples: 4,
    }, opts));
    const s = v.scene;
    s.highDynamicRange = true;
    s.globe.enableLighting = true;
    s.globe.depthTestAgainstTerrain = true;
    s.fog.enabled = true; s.fog.density = 2.0e-4; s.fog.minimumBrightness = 0.1;
    s.skyAtmosphere.show = true;
    s.postProcessStages.fxaa.enabled = true;
    // late-afternoon sun, local time ~16:15 (UTC+5)
    v.clock.currentTime = C.JulianDate.fromIso8601('2026-05-21T11:15:00Z');
    v.clock.shouldAnimate = true;
    return v;
  }

  const main = makeViewer('world', { shadows: true });
  main.shadowMap.size = 2048; main.shadowMap.softShadows = true; main.shadowMap.darkness = 0.35;
  main.scene.postProcessStages.bloom.enabled = true;
  Object.assign(main.scene.postProcessStages.bloom.uniforms, { contrast: 119, brightness: -0.35, delta: 1.0, sigma: 2.2, stepSize: 1.0 });
  window.__sim = { main };
  const fpv = makeViewer('fpv', { contextOptions: { webgl: { preserveDrawingBuffer: true } }, msaaSamples: 1 });
  fpv.scene.screenSpaceCameraController.enableInputs = false;
  fpv.scene.camera.frustum.fov = deg(cfg.cameras.rgb.hfov_deg);
  fpv.scene.camera.frustum.near = 0.3;

  const tilesets = [];
  if (useGoogle) {
    for (const [v, sse] of [[main, 8], [fpv, 20]]) {
      try {
        const opts = { showCreditsOnScreen: true, maximumScreenSpaceError: sse, cacheBytes: 256 * 1024 * 1024 };
        const ts = cfg.google_maps_api_key
          ? await C.Cesium3DTileset.fromUrl('https://tile.googleapis.com/v1/3dtiles/root.json?key=' + cfg.google_maps_api_key, opts)
          : await C.Cesium3DTileset.fromIonAssetId(2275207, opts);
        v.scene.primitives.add(ts);
        v.scene.globe.show = false;
        tilesets.push(ts);
      } catch (e) {
        $('tilesNote').textContent = 'Photorealistic 3D tiles failed (' + e + ') - check the Cesium ion token / Google key in config.json.';
      }
    }
  } else {
    $('tilesNote').textContent = '';
  }

  // ------------------------------------------------------------------ ground height
  let groundHome = useGoogle ? 0 : cfg.ground_home;
  async function sampleGround(scene, lat, lon, known) {
    if (!useGoogle && Number.isFinite(known)) return known;
    const c = C.Cartographic.fromDegrees(lon, lat);
    try {
      if (tilesets.length) {
        const [r] = await scene.sampleHeightMostDetailed([c]);
        if (r && r.height !== undefined) return r.height;
      } else if (cfg.cesium_ion_token) {
        const [r] = await C.sampleTerrainMostDetailed(main.terrainProvider, [c]);
        if (r && r.height !== undefined) return r.height;
      }
    } catch (e) { /* tiles not ready */ }
    return groundHome;
  }
  async function refreshGroundHome() {
    if (!useGoogle) return;
    const h = await sampleGround(main.scene, HOME.lat, HOME.lon);
    if (Number.isFinite(h)) groundHome = h;
  }
  setTimeout(refreshGroundHome, 3000); setTimeout(refreshGroundHome, 10000); setTimeout(refreshGroundHome, 25000);

  // ------------------------------------------------------------------ sprites (procedural, no assets)
  function sprite(kind) {
    const s = 128, cv = document.createElement('canvas'); cv.width = cv.height = s;
    const g = cv.getContext('2d');
    if (kind === 'flame') {
      for (let i = 0; i < 14; i++) {
        const x = s / 2 + (Math.random() - .5) * s * .25, y = s * .55 + (Math.random() - .5) * s * .3, r = s * (.18 + Math.random() * .22);
        const gr = g.createRadialGradient(x, y, 0, x, y, r);
        gr.addColorStop(0, 'rgba(255,250,220,0.55)'); gr.addColorStop(.35, 'rgba(255,190,70,0.35)');
        gr.addColorStop(.7, 'rgba(255,90,10,0.15)'); gr.addColorStop(1, 'rgba(200,30,0,0)');
        g.fillStyle = gr; g.fillRect(0, 0, s, s);
      }
    } else {
      for (let i = 0; i < 22; i++) {
        const x = s / 2 + (Math.random() - .5) * s * .45, y = s / 2 + (Math.random() - .5) * s * .45, r = s * (.12 + Math.random() * .25);
        const v = 200 + Math.random() * 55 | 0;
        const gr = g.createRadialGradient(x, y, 0, x, y, r);
        gr.addColorStop(0, `rgba(${v},${v},${v},0.22)`); gr.addColorStop(1, `rgba(${v},${v},${v},0)`);
        g.fillStyle = gr; g.fillRect(0, 0, s, s);
      }
    }
    return cv;
  }
  const FLAME = sprite('flame'), SMOKE = sprite('smoke');

  // wind vectors (towards = from + 180)
  const windTo = deg((cfg.fire.wind_from_deg + 180) % 360);
  const windSpd = cfg.fire.wind_speed_ms;

  // ------------------------------------------------------------------ fire layer (per viewer)
  class FireLayer {
    constructor(viewer, lod) {
      this.v = viewer; this.lod = lod; this.systems = new Map(); this.ents = [];
      this.plume = null;
    }
    _frame(lat, lon, h) {
      return C.Transforms.eastNorthUpToFixedFrame(C.Cartesian3.fromDegrees(lon, lat, h));
    }
    _wind(lat, lon, h) {
      const m = C.Transforms.eastNorthUpToFixedFrame(C.Cartesian3.fromDegrees(lon, lat, h));
      const w = C.Matrix4.multiplyByPointAsVector(m, new C.Cartesian3(Math.sin(windTo), Math.cos(windTo), 0), new C.Cartesian3());
      const up = C.Matrix4.multiplyByPointAsVector(m, new C.Cartesian3(0, 0, 1), new C.Cartesian3());
      return { w, up };
    }
    _flame(lat, lon, h, inten, size) {
      const { w, up } = this._wind(lat, lon, h);
      const tmp = new C.Cartesian3();
      const r = Math.max(1.5, size * 0.5);
      return this.v.scene.primitives.add(new C.ParticleSystem({
        image: FLAME, modelMatrix: this._frame(lat, lon, h), sizeInMeters: true,
        emitter: new C.CircleEmitter(r),
        emissionRate: (14 + 40 * inten) * this.lod,
        minimumParticleLife: 0.6, maximumParticleLife: 1.4 + inten,
        minimumSpeed: 1.5, maximumSpeed: 3.5 + 3 * inten,
        minimumImageSize: new C.Cartesian2(1.5 + 2 * inten, 2 + 3 * inten),
        maximumImageSize: new C.Cartesian2(3 + 4 * inten, 4 + 6 * inten),
        startScale: 1.0, endScale: 0.35,
        startColor: new C.Color(1.0, 0.85, 0.5, 0.95), endColor: new C.Color(0.9, 0.18, 0.02, 0.0),
        updateCallback: (p, dt) => {
          C.Cartesian3.multiplyByScalar(w, windSpd * 0.35 * dt, tmp); C.Cartesian3.add(p.velocity, tmp, p.velocity);
          C.Cartesian3.multiplyByScalar(up, 2.5 * dt, tmp); C.Cartesian3.add(p.velocity, tmp, p.velocity);
        },
      }));
    }
    _smoke(lat, lon, h, rate, sizeBoost) {
      const { w, up } = this._wind(lat, lon, h);
      const tmp = new C.Cartesian3();
      return this.v.scene.primitives.add(new C.ParticleSystem({
        image: SMOKE, modelMatrix: this._frame(lat, lon, h + 3), sizeInMeters: true,
        emitter: new C.CircleEmitter(4 + sizeBoost),
        emissionRate: rate * this.lod,
        minimumParticleLife: 14, maximumParticleLife: 26,
        minimumSpeed: 2.5, maximumSpeed: 5.5,
        minimumImageSize: new C.Cartesian2(7 + sizeBoost, 7 + sizeBoost), maximumImageSize: new C.Cartesian2(12 + sizeBoost, 12 + sizeBoost),
        startScale: 1.0, endScale: 7.0,
        startColor: new C.Color(0.20, 0.19, 0.18, 0.75), endColor: new C.Color(0.62, 0.62, 0.64, 0.0),
        updateCallback: (p, dt) => {
          C.Cartesian3.multiplyByScalar(w, windSpd * 0.22 * dt, tmp); C.Cartesian3.add(p.velocity, tmp, p.velocity);
          C.Cartesian3.multiplyByScalar(up, 0.35 * dt, tmp); C.Cartesian3.add(p.velocity, tmp, p.velocity);
          C.Cartesian3.multiplyByScalar(p.velocity, 1 - 0.05 * dt, p.velocity);
        },
      }));
    }
    async update(geo) {
      if (this.busy) return;
      this.busy = true;
      try { await this._update(geo); } finally { this.busy = false; }
    }
    async _update(geo) {
      const want = new Map();
      for (const [lat, lon, inten, size, h] of geo.emitters || []) {
        want.set(`${lat.toFixed(4)},${lon.toFixed(4)}`, { lat, lon, inten, size, h });
      }
      // remove dead
      for (const [k, s] of this.systems) {
        if (!want.has(k)) { this.v.scene.primitives.remove(s.flame); if (s.smoke) this.v.scene.primitives.remove(s.smoke); this.systems.delete(k); }
      }
      // add new (top intensity first); smoke only on the strongest few
      let i = 0;
      const sorted = [...want.entries()].sort((a, b) => b[1].inten - a[1].inten);
      for (const [k, e] of sorted) {
        i++;
        const cur = this.systems.get(k);
        if (cur) { cur.flame.emissionRate = (14 + 40 * e.inten) * this.lod; continue; }
        const h = await sampleGround(this.v.scene, e.lat, e.lon, e.h);
        const flame = this._flame(e.lat, e.lon, h, e.inten, e.size);
        const smoke = i <= 10 ? this._smoke(e.lat, e.lon, h, 1.2 + 1.5 * e.inten, 0) : null;
        this.systems.set(k, { flame, smoke });
      }
      // big column plume at the fire centroid
      const tr = geo.truth;
      if (tr && sorted.length) {
        const [lat, lon] = tr.centroid;
        if (!this.plume || Math.abs(this.plume.lat - lat) + Math.abs(this.plume.lon - lon) > 0.0002) {
          if (this.plume) this.v.scene.primitives.remove(this.plume.ps);
          const h = await sampleGround(this.v.scene, lat, lon, tr.centroid_h);
          this.plume = { lat, lon, ps: this._smoke(lat, lon, h + 8, 2.5, 10) };
        }
      }
      // burn scar + glowing active front (draped on terrain / 3D tiles)
      for (const e of this.ents) this.v.entities.remove(e);
      this.ents = [];
      const poly = (pts, color) => this.v.entities.add({
        polygon: {
          hierarchy: C.Cartesian3.fromDegreesArray(pts.flatMap(p => [p[1], p[0]])),
          material: color, classificationType: C.ClassificationType.BOTH,
        }
      });
      for (const p of geo.burned || []) if (p.length > 2) this.ents.push(poly(p, new C.Color(0.05, 0.04, 0.035, 0.88)));
      for (const p of geo.active || []) if (p.length > 2) this.ents.push(poly(p, new C.Color(1.0, 0.33, 0.04, 0.55)));
    }
  }
  const fireMain = new FireLayer(main, 1.0), fireFpv = new FireLayer(fpv, 0.6);

  // ------------------------------------------------------------------ OSM buildings + instanced trees
  const treeShaders = [];
  if (!useGoogle) {
    const sc = await (await fetch('/api/scene')).json();
    const palette = ['#e9e4d8', '#ddd5c4', '#f2efe8', '#cfc6b4', '#d8cbb0', '#b9a58b', '#c9c3b8'].map(c => C.Color.fromCssColorString(c));
    const origin = C.Cartesian3.fromDegrees(sc.trees_origin[1], sc.trees_origin[0], sc.trees_origin[2]);
    const enu = C.Transforms.eastNorthUpToFixedFrame(origin);
    const toLocal = C.Matrix4.inverseTransformation(enu, new C.Matrix4());
    const G = cfg.fire_grid;
    for (const v of [main, fpv]) {
      if (sc.buildings.length) {
        const inst = sc.buildings.map((b, i) => new C.GeometryInstance({
          geometry: new C.PolygonGeometry({
            polygonHierarchy: new C.PolygonHierarchy(C.Cartesian3.fromDegreesArray(b.pts.flatMap(p => [p[1], p[0]]))),
            height: b.base - 0.5, extrudedHeight: b.base + b.h, vertexFormat: C.PerInstanceColorAppearance.VERTEX_FORMAT }),
          attributes: { color: C.ColorGeometryInstanceAttribute.fromColor(palette[i % palette.length]) } }));
        v.scene.primitives.add(new C.Primitive({ geometryInstances: inst,
          appearance: new C.PerInstanceColorAppearance({ translucent: false, closed: true }), shadows: C.ShadowMode.ENABLED }));
      }
      const shader = new C.CustomShader({
        uniforms: {
          u_burn: { type: C.UniformType.SAMPLER_2D, value: new C.TextureUniform({ typedArray: new Uint8Array([0, 0, 0, 255]), width: 1, height: 1 }) },
          u_toLocal: { type: C.UniformType.MAT4, value: toLocal },
          u_grid: { type: C.UniformType.VEC4, value: new C.Cartesian4(G.e0, G.n0, G.size, 0) },
        },
        fragmentShaderText: `
          void fragmentMain(FragmentInput fsInput, inout czm_modelMaterial material) {
            vec3 p = (u_toLocal * vec4(fsInput.attributes.positionWC, 1.0)).xyz;
            vec2 uv = (p.xy - u_grid.xy) / u_grid.z;
            if (uv.x > 0.0 && uv.x < 1.0 && uv.y > 0.0 && uv.y < 1.0) {
              vec4 b = texture(u_burn, uv);
              vec3 charcoal = vec3(0.035, 0.03, 0.026) + 0.02 * fract(sin(dot(p.xy, vec2(12.9, 78.2))) * 43758.5);
              material.diffuse = mix(material.diffuse, charcoal, b.r);
              float flick = 0.65 + 0.35 * sin(u_grid.w * 11.0 + p.x * 0.9 + p.z * 1.7);
              material.emissive += b.g * flick * vec3(2.2, 0.75, 0.12);
            }
          }`,
      });
      treeShaders.push(shader);
      C.Model.fromGltfAsync({ url: '/trees.glb', modelMatrix: enu, customShader: shader,
        shadows: v === main ? C.ShadowMode.ENABLED : C.ShadowMode.DISABLED }).then(m => v.scene.primitives.add(m))
        .catch(e => console.error('trees', e));
    }
    async function refreshBurn() {
      try {
        const buf = new Uint8Array(await (await fetch('/api/burnmask', { cache: 'no-store' })).arrayBuffer());
        for (const s of treeShaders) s.setUniform('u_burn', new C.TextureUniform({ typedArray: buf, width: G.n, height: G.n }));
      } catch (e) { /* server busy */ }
    }
    refreshBurn(); setInterval(refreshBurn, 3000);
    main.scene.preRender.addEventListener(() => {
      const t = performance.now() / 1000;
      for (const s of treeShaders) s.setUniform('u_grid', new C.Cartesian4(G.e0, G.n0, G.size, t % 1000));
    });
  }

  // ------------------------------------------------------------------ drone
  const pose = { prev: null, cur: null };
  function lerpPose() {
    const a = pose.prev, b = pose.cur;
    if (!b) return null;
    if (!a) return b.v;
    const span = Math.max(30, b.t - a.t);
    const k = Math.min(1.25, (performance.now() - 100 - a.t) / span);
    const L = (x, y) => x + (y - x) * k;
    let dy = ((b.v.yaw - a.v.yaw + 540) % 360) - 180;
    return { lat: L(a.v.lat, b.v.lat), lon: L(a.v.lon, b.v.lon), alt: L(a.v.alt, b.v.alt),
             yaw: a.v.yaw + dy * k, roll: L(a.v.roll, b.v.roll), pitch: L(a.v.pitch, b.v.pitch) };
  }
  const dronePos = () => {
    const p = lerpPose(); if (!p) return C.Cartesian3.fromDegrees(HOME.lon, HOME.lat, groundHome + 0.2);
    return C.Cartesian3.fromDegrees(p.lon, p.lat, groundHome + Math.max(0.12, p.alt - HOME.alt_amsl) + 0.12);
  };
  const droneOri = () => {
    const p = lerpPose() || { yaw: HOME.heading, pitch: 0, roll: 0 };
    return C.Transforms.headingPitchRollQuaternion(dronePos(),
      new C.HeadingPitchRoll(deg(p.yaw - 90), deg(-p.pitch), deg(p.roll)));
  };
  const drone = window.__drone = main.entities.add({
    position: new C.CallbackProperty(dronePos, false),
    orientation: new C.CallbackProperty(droneOri, false),
    model: { uri: '/drone.glb', scale: 1.6, minimumPixelSize: 48, maximumScale: 400, shadows: C.ShadowMode.ENABLED },
  });
  // home pad marker
  main.entities.add({ position: C.Cartesian3.fromDegrees(HOME.lon, HOME.lat),
    ellipse: { semiMajorAxis: 3, semiMinorAxis: 3, material: C.Color.fromCssColorString('#2fd3ff').withAlpha(0.45),
               classificationType: C.ClassificationType.BOTH } });
  main.entities.add({ position: C.Cartesian3.fromDegrees(HOME.lon, HOME.lat, 0),
    label: { text: 'HOME', font: '13px sans-serif', fillColor: C.Color.CYAN, outlineWidth: 3, style: C.LabelStyle.FILL_AND_OUTLINE,
             heightReference: C.HeightReference.CLAMP_TO_GROUND, verticalOrigin: C.VerticalOrigin.BOTTOM,
             pixelOffset: new C.Cartesian2(0, -10), disableDepthTestDistance: Number.POSITIVE_INFINITY } });
  const rep = cfg.mission.reported_location;
  main.entities.add({ position: C.Cartesian3.fromDegrees(rep.lon, rep.lat, 0),
    label: { text: 'FIRE REPORT', font: '12px sans-serif', fillColor: C.Color.ORANGE, outlineWidth: 3, style: C.LabelStyle.FILL_AND_OUTLINE,
             heightReference: C.HeightReference.CLAMP_TO_GROUND, verticalOrigin: C.VerticalOrigin.BOTTOM,
             pixelOffset: new C.Cartesian2(0, -40), disableDepthTestDistance: Number.POSITIVE_INFINITY } });

  // flight trail
  const trail = [];
  main.entities.add({ polyline: { positions: new C.CallbackProperty(() => trail, false), width: 2,
    material: new C.PolylineGlowMaterialProperty({ glowPower: 0.15, color: C.Color.CYAN.withAlpha(0.8) }) } });

  // ------------------------------------------------------------------ measured analysis overlay
  let overlayOn = true, overlayEnts = [];
  function drawOverlay(geo) {
    for (const e of overlayEnts) main.entities.remove(e);
    overlayEnts = [];
    if (!overlayOn || !geo) return;
    const line = (pts, color, width, dash) => main.entities.add({ polyline: {
      positions: C.Cartesian3.fromDegreesArray([...pts, pts[0]].flatMap(p => [p[1], p[0]])),
      width, clampToGround: true, classificationType: C.ClassificationType.BOTH,
      material: dash ? new C.PolylineDashMaterialProperty({ color, dashLength: 16 }) : color } });
    for (const p of geo.perimeter || []) overlayEnts.push(line(p, C.Color.RED, 3));
    const proj = geo.projection || {};
    for (const k in proj) overlayEnts.push(line(proj[k], k.includes('60') ? C.Color.YELLOW.withAlpha(0.7) : C.Color.ORANGE, 2, true));
  }

  // ------------------------------------------------------------------ cameras
  let view = 'chase', chaseHeading = deg(HOME.heading);
  main.camera.setView({ destination: C.Cartesian3.fromDegrees(HOME.lon - 0.0006, HOME.lat - 0.0006, groundHome + 60),
    orientation: { heading: deg(HOME.heading), pitch: deg(-25), roll: 0 } });
  document.querySelectorAll('[data-view]').forEach(b => b.onclick = () => {
    document.querySelectorAll('[data-view]').forEach(x => x.classList.toggle('on', x === b));
    view = b.dataset.view;
    document.body.classList.toggle('fpvmain', view === 'fpv');
    main.camera.lookAtTransform(C.Matrix4.IDENTITY);
    if (view === 'fire') {
      const t = lastTruth ? lastTruth.centroid : [rep.lat, rep.lon];
      main.camera.flyTo({ destination: C.Cartesian3.fromDegrees(t[1] - 0.0016, t[0] - 0.0016, groundHome + 110),
        orientation: { heading: deg(45), pitch: deg(-28), roll: 0 } });
    }
  });
  const toggle = (id, fn) => { const b = $(id); b.onclick = () => { b.classList.toggle('on'); fn(b.classList.contains('on')); }; };
  toggle('tShadows', on => main.shadows = on);
  toggle('tOverlay', on => { overlayOn = on; drawOverlay(lastGeo); });
  toggle('tVtx', on => $('vtxWrap').style.display = on ? '' : 'none');

  let gimbal = -20;
  const t0view = performance.now();
  main.scene.preRender.addEventListener(() => {
    const p = lerpPose();
    if (!p) return;
    const pos = dronePos();
    const ts = (performance.now() - t0view) / 1000;
    chaseHeading += (((deg(p.yaw) - chaseHeading + 3 * Math.PI) % (2 * Math.PI)) - Math.PI) * 0.05;
    if (view === 'chase') {
      main.camera.lookAt(pos, new C.HeadingPitchRange(chaseHeading, deg(-14), 10));
    } else if (view === 'cine') {          // slow cinematic orbit around the fire
      const tr = lastTruth;
      const tgt = tr ? C.Cartesian3.fromDegrees(tr.centroid[1], tr.centroid[0], (tr.centroid_h || groundHome) + 20) : pos;
      main.camera.lookAt(tgt, new C.HeadingPitchRange(deg(200) + ts * 0.035, deg(-22), 330));
    } else if (view === 'pad') {           // close orbit around the drone (on the pad / landing)
      main.camera.lookAt(pos, new C.HeadingPitchRange(deg(HOME.heading + 150) + ts * 0.12, deg(-12), 7));
    } else if (view === 'wide') {          // wide side-on follow shot
      main.camera.lookAt(pos, new C.HeadingPitchRange(chaseHeading + deg(70), deg(-16), 45));
    } else if (view === 'top') {           // high oblique over the fire showing the orbit
      const tr = lastTruth;
      const tgt = tr ? C.Cartesian3.fromDegrees(tr.centroid[1], tr.centroid[0], tr.centroid_h || groundHome) : pos;
      main.camera.lookAt(tgt, new C.HeadingPitchRange(deg(225), deg(-58), 420));
    }
  });
  fpv.scene.preRender.addEventListener(() => {
    const p = lerpPose();
    if (!p) return;
    const pos = C.Cartesian3.fromDegrees(p.lon, p.lat, groundHome + Math.max(0.3, p.alt - HOME.alt_amsl));
    fpv.camera.setView({ destination: pos, orientation: { heading: deg(p.yaw), pitch: deg(gimbal), roll: 0 } });
  });

  // ------------------------------------------------------------------ recording mode (tools/record_mission.py)
  const REC = new URLSearchParams(location.search).has('rec');
  window.__rec = {
    setView(v) {
      const b = document.querySelector(`[data-view="${v}"]`);
      if (b) { b.click(); return v; }
      view = v; document.body.classList.remove('fpvmain');
      main.camera.lookAtTransform(C.Matrix4.IDENTITY);
      return v;
    },
    view: () => view,
  };
  if (REC) {
    document.body.classList.add('rec');
    let last = 0;
    const fps = 12;
    const cap = (viewer, src) => () => {
      if ((view === 'fpv') !== (src === 'fpv')) return;
      const now = performance.now();
      if (now - last < 1000 / fps) return;
      last = now;
      const t = Date.now();
      viewer.scene.canvas.toBlob(b => b && fetch('/rec/frame', { method: 'POST', headers: { 'X-T': String(t), 'X-Src': src }, body: b }),
        'image/jpeg', 0.86);
    };
    main.scene.postRender.addEventListener(cap(main, 'main'));
    fpv.scene.postRender.addEventListener(cap(fpv, 'fpv'));
  }

  // ------------------------------------------------------------------ Pi-camera frames -> brain
  const ws = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws');
  ws.binaryType = 'arraybuffer';
  const grab = document.createElement('canvas'); grab.width = cfg.cameras.rgb.width; grab.height = cfg.cameras.rgb.height;
  const gctx = grab.getContext('2d');
  setInterval(() => {
    if (ws.readyState !== 1 || !pose.cur) return;
    gctx.drawImage(fpv.scene.canvas, 0, 0, grab.width, grab.height);
    grab.toBlob(b => b && b.arrayBuffer().then(buf => ws.readyState === 1 && ws.send(buf)), 'image/jpeg', 0.72);
  }, 200);

  // ------------------------------------------------------------------ telemetry + UI
  let lastTruth = null, lastGeo = null, lastGeoKey = '', lastTrail = 0;
  const fmt = (x, d = 1) => (x === null || x === undefined || Number.isNaN(x)) ? '—' : (+x).toFixed(d);
  function statsTable(m, t) {
    m = m || {}; t = t || {};
    const rows = [
      ['Burned area m²', fmt(m.area_m2, 0), fmt(t.area_m2, 0)],
      ['Perimeter m', fmt(m.perimeter_m, 0), '—'],
      ['Head ROS m/min', fmt(m.head_ros_m_per_min, 2), fmt(t.head_ros_m_per_min, 2)],
      ['Spread dir °', m.spread_dir_deg != null ? `${fmt(m.spread_dir_deg, 0)} ${m.spread_dir}` : '—', fmt(t.spread_direction_deg, 0)],
      ['Growth m²/min', fmt(m.growth_m2_per_min, 0), '—'],
      ['Max temp °C', fmt(m.max_temp_c, 0), fmt(t.max_temp_c, 0)],
      ['FRP MW', fmt(m.frp_mw, 2), '—'],
      ['Byram kW/m', fmt(m.byram_intensity_kw_m, 0), '—'],
      ['Flame length m', fmt(m.flame_length_m, 1), '—'],
      ['Centroid', m.centroid ? `${m.centroid[0].toFixed(5)}, ${m.centroid[1].toFixed(5)}` : '—',
        t.centroid ? `${t.centroid[0].toFixed(5)}, ${t.centroid[1].toFixed(5)}` : '—'],
      ['Hotspots', m.hotspots ? m.hotspots.length : '—', '—'],
    ];
    $('statTable').innerHTML = rows.map(r => `<tr><td>${r[0]}</td><td class="m">${r[1]}</td><td class="t">${r[2]}</td></tr>`).join('');
  }
  statsTable();

  let brainStats = null;
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === 'pose') {
      const v = msg.v;
      if (v.connected && v.lat) { pose.prev = pose.cur; pose.cur = { v, t: performance.now() }; }
      $('link').textContent = v.connected ? 'SITL linked' : 'SITL offline';
      $('link').className = 'pill ' + (v.connected ? 'ok' : 'bad');
      $('mode').textContent = v.mode; $('alt').textContent = fmt(v.alt - HOME.alt_amsl, 1);
      $('gs').textContent = fmt(v.gs, 1); $('hdg').textContent = fmt(v.yaw, 0); $('batt').textContent = v.batt_pct;
      $('armed').textContent = v.armed ? 'ARMED' : 'DISARMED'; $('armed').className = 'pill ' + (v.armed ? 'arm' : '');
      const b = msg.brain || {};
      $('phase').textContent = b.phase || '--';
      if (b.gimbal_pitch !== undefined && b.gimbal_pitch !== null) gimbal = b.gimbal_pitch;
      $('log').textContent = (b.log || []).join('\n');
      brainStats = b.stats; statsTable(brainStats, lastTruth);
      const key = JSON.stringify(b.perimeter && b.perimeter.perimeter ? b.perimeter.perimeter.map(p => p.length) : null) + (b.stats ? b.stats.time_s : '');
      if (key !== lastGeoKey) { lastGeoKey = key; lastGeo = b.perimeter; drawOverlay(lastGeo); }
      if (v.armed && performance.now() - lastTrail > 500) {
        trail.push(C.Cartesian3.fromDegrees(v.lon, v.lat, groundHome + v.alt - HOME.alt_amsl)); lastTrail = performance.now();
        if (trail.length > 3000) trail.shift();
      }
    } else if (msg.type === 'fire') {
      lastTruth = msg.truth;
      fireMain.update(msg); fireFpv.update(msg);
    }
  };
  $('vtx').src = '/vtx.mjpg';
})();

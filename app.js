(() => {
  const LOOP_SECONDS = 12.0;
  const PART_COUNT = 27;

  const canvas = document.getElementById("canvas");
  const gl = canvas.getContext("webgl2", {
    alpha: false,
    antialias: true,
    powerPreference: "high-performance",
    premultipliedAlpha: false,
  });

  if (!gl) {
    document.body.style.background = "#000";
    return;
  }

  const bundle = window.LILY_BUNDLE;
  if (!bundle || !bundle.rig || !bundle.images) {
    console.error("LILY_BUNDLE missing.");
    return;
  }
  const rig = bundle.rig;
  const ART_W = rig.canvas.w;
  const ART_H = rig.canvas.h;

  // Deterministic part ID registry (0..26)
  const PART_ID = {
    stems: 0,
    top_bud: 1,
    drooping_bell: 2,
    ul_throat: 3,
    mr_throat: 4,
    ll_throat: 5,
    ul_stamens: 6,
    mr_stamens: 7,
    ll_stamens: 8,
  };
  const flowerNames = ["ul", "mr", "ll"];
  let nextId = 9;
  for (const fn of flowerNames) {
    for (let i = 0; i < 6; i++) {
      PART_ID[`${fn}_petal_${i}`] = nextId++;
    }
  }

  // Per-part metadata arrays for uniform upload
  const uCenter = new Float32Array(PART_COUNT * 2);
  const uTip = new Float32Array(PART_COUNT * 2);
  // uParams: [flowerIdx (-1 if non-flower), phase, swayAmp, openAmp]
  const uParams = new Float32Array(PART_COUNT * 4);

  uCenter[0] = 520; uCenter[1] = 948;
  uTip[0] = 520; uTip[1] = 50;
  uParams.set([-1, 0.0, 1.0, 0.0], 0);

  uCenter[2] = rig.top_bud.pivot[0]; uCenter[3] = rig.top_bud.pivot[1];
  uTip[2] = 582; uTip[3] = 5;
  uParams.set([-1, 1.15, 5.5, 0.0], 4);

  uCenter[4] = rig.drooping_bell.pivot[0]; uCenter[5] = rig.drooping_bell.pivot[1];
  uTip[4] = 705; uTip[5] = 810;
  uParams.set([-1, 2.95, 8.5, 0.0], 8);

  const flowerMeta = [
    { name: "ul", phase: 0.35, center: rig.flowers.ul.center },
    { name: "mr", phase: 2.25, center: rig.flowers.mr.center },
    { name: "ll", phase: 4.10, center: rig.flowers.ll.center },
  ];

  // Deterministic pseudo-random per-petal phases & amplitudes for organic asymmetry
  const petalPhases = [
    [0.10, 1.35, 2.75, 3.80, 5.05, 1.95], // ul
    [1.80, 3.15, 4.45, 0.55, 2.35, 5.60], // mr
    [3.60, 4.90, 0.85, 2.15, 5.30, 1.45], // ll
  ];
  const petalSwayAmps = [
    [9.2, 8.2, 9.4, 8.6, 7.8, 8.8],
    [9.8, 8.4, 8.0, 9.2, 9.6, 6.4],
    [8.6, 9.5, 8.8, 8.2, 9.6, 10.2],
  ];
  const petalOpenAmps = [
    [5.2, 5.4, 4.8, 5.2, 4.6, 5.2],
    [5.4, 4.8, 4.4, 5.4, 5.0, 4.6],
    [5.2, 5.4, 4.8, 4.6, 5.2, 5.8],
  ];

  flowerMeta.forEach((fm, fIdx) => {
    const tIdx = 3 + fIdx;
    uCenter[tIdx * 2] = fm.center[0];
    uCenter[tIdx * 2 + 1] = fm.center[1];
    uTip[tIdx * 2] = fm.center[0];
    uTip[tIdx * 2 + 1] = fm.center[1] - 40;
    uParams.set([fIdx, fm.phase, 0.0, 1.0], tIdx * 4);

    const sIdx = 6 + fIdx;
    uCenter[sIdx * 2] = fm.center[0];
    uCenter[sIdx * 2 + 1] = fm.center[1];
    uTip[sIdx * 2] = fm.center[0];
    uTip[sIdx * 2 + 1] = fm.center[1] - 180;
    uParams.set([fIdx, fm.phase + 0.55, 5.8, 0.0], sIdx * 4);

    const petals = rig.flowers[fm.name].petals;
    petals.forEach((pm, pIdx) => {
      const pid = PART_ID[pm.id];
      uCenter[pid * 2] = pm.center[0];
      uCenter[pid * 2 + 1] = pm.center[1];
      uTip[pid * 2] = pm.tip[0];
      uTip[pid * 2 + 1] = pm.tip[1];
      uParams.set([
        fIdx,
        petalPhases[fIdx][pIdx],
        petalSwayAmps[fIdx][pIdx],
        petalOpenAmps[fIdx][pIdx],
      ], pid * 4);
    });
  });

  // Shared GLSL botanical kinematics block (executed identically by meshes, hairs, and point-lines)
  const GLSL_KINEMATICS = /* glsl */ `
    #define PI 3.14159265359
    #define PART_COUNT ${PART_COUNT}

    uniform float u_omega;
    uniform vec2 u_artSize;
    uniform vec4 u_viewRect; // (scaleX, scaleY, offsetX, offsetY) in clip space
    uniform vec2 u_center[PART_COUNT];
    uniform vec2 u_tip[PART_COUNT];
    uniform vec4 u_params[PART_COUNT];

    vec2 stemDisp(vec2 p) {
      float h = clamp((948.0 - p.y) / 900.0, 0.0, 1.0);
      float bend = pow(h, 1.42);
      float side = smoothstep(465.0, 560.0, p.x);

      float swayL = 11.0 * sin(u_omega - 1.12 * h) + 3.0 * sin(2.0 * u_omega - 1.68 * h + 0.9);
      float swayR = 10.2 * sin(u_omega + 0.72 - 1.02 * h) + 2.8 * sin(2.0 * u_omega + 1.4 - 1.58 * h);
      float dx = mix(swayL, swayR, side) * bend;

      // Left-jutting leaf secondary flutter around (380..455, 370..470)
      float leafW = smoothstep(460.0, 385.0, p.x) *
                    smoothstep(340.0, 410.0, p.y) *
                    smoothstep(495.0, 440.0, p.y);
      float leafDy = leafW * (4.5 * sin(u_omega + 1.7 - p.x * 0.03) + 1.5 * sin(2.0 * u_omega + 0.4));
      float leafDx = leafW * (2.2 * cos(u_omega + 1.7));

      float dy = -0.024 * abs(dx) * h + leafDy;
      return vec2(dx + leafDx, dy);
    }

    vec2 flowerDelta(int fIdx) {
      if (fIdx == 0) { // Upper-Left
        vec2 base = stemDisp(vec2(420.0, 260.0));
        return base + vec2(
          4.8 * sin(u_omega + 0.35) + 1.6 * sin(2.0 * u_omega + 1.2),
          2.6 * cos(u_omega + 0.55) + 0.8 * sin(2.0 * u_omega + 0.2)
        );
      } else if (fIdx == 1) { // Middle-Right
        vec2 base = stemDisp(vec2(570.0, 360.0));
        return base + vec2(
          5.2 * sin(u_omega + 2.25) + 1.8 * sin(2.0 * u_omega + 0.4),
          2.8 * cos(u_omega + 2.40) + 0.9 * sin(2.0 * u_omega + 1.7)
        );
      } else { // Lower-Left
        vec2 base = stemDisp(vec2(455.0, 660.0));
        return base + vec2(
          4.4 * sin(u_omega + 4.10) + 1.5 * sin(2.0 * u_omega + 2.8),
          2.4 * cos(u_omega + 3.90) + 0.7 * sin(2.0 * u_omega + 0.9)
        );
      }
    }

    vec2 deformPart(int partId, vec2 p, out float waveOut, out vec2 uvPetalOut) {
      waveOut = 0.0;
      uvPetalOut = vec2(0.0);

      if (partId == 0) {
        // Stems & leaves
        return p + stemDisp(p);
      }
      if (partId == 1) {
        // Top unopened bud anchored at (575, 125)
        vec2 piv = u_center[1];
        vec2 base = stemDisp(piv);
        float u = clamp((piv.y - p.y) / 125.0, 0.0, 1.25);
        float bend = pow(u, 1.42);
        float dx = (5.2 * sin(u_omega + 1.15 - 0.85 * u) + 1.6 * sin(2.0 * u_omega + 2.1 - 1.2 * u)) * bend;
        float dy = -0.04 * abs(dx) * u;
        waveOut = sin(u_omega + 1.15 - 0.85 * u) * u;
        return p + base + vec2(dx, dy);
      }
      if (partId == 2) {
        // Bottom-right drooping bell anchored at (655, 578)
        vec2 piv = u_center[2];
        vec2 base = stemDisp(piv);
        float u = clamp((p.y - piv.y) / 235.0, 0.0, 1.15);
        float bend = pow(u, 1.38);
        float tipRipple = sin(2.0 * u_omega + p.x * 0.032 + 0.7) * 2.4 * bend;
        float dx = (8.2 * sin(u_omega + 2.95 - 1.3 * u) + 2.2 * sin(2.0 * u_omega + 0.6)) * bend + tipRipple;
        float dy = 1.6 * cos(u_omega + 2.95 - u) * bend;
        waveOut = sin(u_omega + 2.95 - 1.3 * u) * u;
        return p + base + vec2(dx, dy);
      }

      vec4 prm = u_params[partId];
      int fIdx = int(prm.x + 0.5);
      vec2 fDelta = flowerDelta(fIdx);
      vec2 ctr = u_center[partId];

      if (partId >= 3 && partId <= 5) {
        // Soft center throat cushion
        vec2 rel = p - ctr;
        float breath = 1.0 + 0.016 * sin(u_omega + prm.y);
        return ctr + rel * breath + fDelta;
      }

      if (partId >= 6 && partId <= 8) {
        // Stamens & anthers: delicate elastic tremor with phase lag behind flower
        vec2 rel = p - ctr;
        float r = length(rel);
        float u = clamp(r / 195.0, 0.0, 1.15);
        float ang = atan(rel.y, rel.x);
        vec2 tang = r > 1.0 ? vec2(-rel.y, rel.x) / r : vec2(0.0, 1.0);
        vec2 rad = r > 1.0 ? rel / r : vec2(1.0, 0.0);
        float lag = prm.y;
        float sway = (prm.z * sin(u_omega + lag - 1.5 * u + ang * 0.35)
                    + 2.1 * sin(2.0 * u_omega + lag * 1.4 + ang * 2.2 - 2.1 * u)) * pow(u, 1.45);
        float bob = 2.2 * cos(2.0 * u_omega + lag + ang * 1.5) * pow(u, 1.3);
        waveOut = sin(2.0 * u_omega + lag + ang * 2.0) * u;
        return p + fDelta + tang * sway + rad * bob;
      }

      // Individual Petals (partId 9..26)
      vec2 tip = u_tip[partId];
      vec2 spine = tip - ctr;
      float sLen = max(1.0, length(spine));
      vec2 S = spine / sLen;
      vec2 N = vec2(-S.y, S.x);

      vec2 rel = p - ctr;
      float u = clamp(dot(rel, S) / sLen, 0.0, 1.28);
      float v = dot(rel, N) / 85.0;
      uvPetalOut = vec2(u, v);

      float ph = prm.y;
      float swayAmp = prm.z;
      float openAmp = prm.w;
      float fPhase = fIdx == 0 ? 0.35 : (fIdx == 1 ? 2.25 : 4.10);

      // Subtle opening & closing breath (locked to 0 at u=0)
      float openWave = 0.62 * sin(u_omega + fPhase) + 0.38 * sin(u_omega + ph);
      float openDisp = openAmp * openWave * pow(u, 1.35);

      // Independent petal sway & supple tip flex
      float flexWave = sin(u_omega + ph - 1.65 * u) + 0.36 * sin(2.0 * u_omega + ph * 1.85 - 2.35 * u);
      float swayDisp = swayAmp * flexWave * pow(u, 1.62);

      // Gentle ruffled edge curl & organic ripple
      float curlDisp = 2.9 * sin(u_omega + ph * 1.4 + 1.55 * v - 1.95 * u) * pow(u, 1.25) * (0.35 + 0.65 * abs(v));

      // Gentle breeze drift across the whole petal aligned with wind
      vec2 breeze = vec2(
        2.4 * sin(u_omega - 0.003 * p.x - 0.002 * p.y),
        1.6 * cos(u_omega - 0.002 * p.x + 0.003 * p.y)
      ) * pow(u, 1.2);

      waveOut = flexWave * u;
      return p + fDelta + S * (openDisp + curlDisp * 0.45) + N * (swayDisp + curlDisp) + breeze;
    }

    vec4 toClip(vec2 p) {
      vec2 clip = p * u_viewRect.xy + u_viewRect.zw;
      return vec4(clip, 0.0, 1.0);
    }
  `;

  const MESH_VS = /* glsl */ `#version 300 es
    precision highp float;
    precision highp int;
    layout(location = 0) in vec2 a_pos;
    layout(location = 1) in vec2 a_texUv;
    uniform int u_partId;

    out vec2 v_texUv;
    out float v_wave;
    out vec2 v_uvPetal;
    out vec2 v_worldPos;

    ${GLSL_KINEMATICS}

    void main() {
      float wave;
      vec2 uvP;
      vec2 pos = deformPart(u_partId, a_pos, wave, uvP);
      v_texUv = a_texUv;
      v_wave = wave;
      v_uvPetal = uvP;
      v_worldPos = pos;
      gl_Position = toClip(pos);
    }
  `;

  const MESH_FS = /* glsl */ `#version 300 es
    precision highp float;
    precision highp int;
    in vec2 v_texUv;
    in float v_wave;
    in vec2 v_uvPetal;
    in vec2 v_worldPos;

    uniform sampler2D u_tex;
    uniform int u_partId;
    uniform float u_omega;
    uniform vec4 u_params[${PART_COUNT}];

    out vec4 outColor;

    void main() {
      vec4 tex = texture(u_tex, v_texUv);
      if (tex.a < 0.01) discard;

      vec3 col = tex.rgb;
      float alpha = tex.a;

      if (u_partId >= 9) {
        // Dynamic blue lighting, edge highlights, and delicate horizontal micro-scanline shimmer on petals
        float lum = dot(col, vec3(0.2126, 0.7152, 0.0722));
        float blueDom = clamp((col.b - max(col.r, col.g) * 0.85) * 2.0, 0.0, 1.0);
        float ph = u_params[u_partId].y;

        // Traveling luminous blue wave along petal spine & edges
        float lightWave = 0.5 + 0.5 * sin(u_omega - 2.3 * v_uvPetal.x + 1.4 * v_uvPetal.y + ph);
        float breathLum = 0.94 + 0.11 * lightWave + 0.045 * v_wave;

        // Subtle cyan-electric sheen on bright ridges & curved petal edges
        float ridgeMask = smoothstep(0.32, 0.82, lum) * blueDom;
        float edgeGlow = smoothstep(0.45, 0.95, abs(v_uvPetal.y)) * smoothstep(0.15, 0.85, v_uvPetal.x) * blueDom;
        vec3 cyanSheen = vec3(0.14, 0.52, 0.98) * (0.14 * ridgeMask * lightWave + 0.12 * edgeGlow * (0.5 + 0.5 * sin(u_omega + ph)));

        // Subtle animated micro-scanline shimmer echoing the horizontal stroke texture
        float scan = 0.965 + 0.055 * sin(v_worldPos.y * 1.45 + u_omega * 2.0 + v_worldPos.x * 0.025) * blueDom;

        col = mix(col, col * breathLum * scan + cyanSheen, blueDom * 0.92);
      } else if (u_partId >= 6 && u_partId <= 8) {
        // Subtle warm golden shimmer on orange anthers & yellow-green filaments
        float warmGlow = 0.96 + 0.06 * sin(u_omega + v_worldPos.x * 0.03 + v_worldPos.y * 0.02);
        col *= warmGlow;
      } else if (u_partId == 2) {
        // Subtle light ripple on drooping bell
        col *= 0.96 + 0.06 * v_wave;
      }

      outColor = vec4(clamp(col, 0.0, 1.0), alpha);
    }
  `;

  // Anti-aliased ribbon shader for Hair Filaments & Horizontal Point-Lines
  const RIBBON_VS = /* glsl */ `#version 300 es
    precision highp float;
    precision highp int;
    // Per-vertex attributes:
    // a_endA: (x, y, partIdA, s)
    // a_endB: (x, y, partIdB, width)  (for hairs: endB.xy = unit normal, endB.z = length, endB.w = width)
    // a_meta: (bright, phase, sideSign (-1 or +1), mode (0=hair, 1=point-line))
    layout(location = 0) in vec4 a_endA;
    layout(location = 1) in vec4 a_endB;
    layout(location = 2) in vec4 a_meta;

    uniform vec2 u_invViewport;

    out float v_across;
    out float v_s;
    out float v_bright;
    out float v_phase;
    out float v_mode;

    ${GLSL_KINEMATICS}

    vec2 evalRibbonPoint(float s, out vec2 tanDir) {
      float mode = a_meta.w;
      if (mode < 0.5) {
        // Hair filament rooted at a_endA.xy on partIdA
        int pid = int(a_endA.z + 0.5);
        float w; vec2 uvP;
        vec2 root = deformPart(pid, a_endA.xy, w, uvP);
        vec2 nrm = a_endB.xy;
        float len = a_endB.z;
        float ph = a_meta.y;

        // Hair flutter perpendicular to normal + slight curve
        vec2 tang = vec2(-nrm.y, nrm.x);
        float flutter = (2.8 * sin(u_omega + ph - 2.4 * s) + 1.3 * sin(2.0 * u_omega + ph * 1.7 - 3.1 * s)) * pow(s, 1.35);
        float flex = len * (0.08 * sin(u_omega + ph * 0.7)) * s * s;

        vec2 pos = root + nrm * (len * s + flex) + tang * flutter;
        // Analytical-ish tangent
        float ds = 0.05;
        float s2 = s + ds;
        float fl2 = (2.8 * sin(u_omega + ph - 2.4 * s2) + 1.3 * sin(2.0 * u_omega + ph * 1.7 - 3.1 * s2)) * pow(s2, 1.35);
        vec2 pos2 = root + nrm * (len * s2) + tang * fl2;
        tanDir = normalize(pos2 - pos + vec2(1e-4, 0.0));
        return pos;
      } else {
        // Horizontal point-line bridging partL (a_endA.z) and partR (a_endB.z)
        int pidL = int(a_endA.z + 0.5);
        int pidR = int(a_endB.z + 0.5);
        float w1, w2; vec2 uv1, uv2;
        vec2 pL = deformPart(pidL, a_endA.xy, w1, uv1);
        vec2 pR = deformPart(pidR, a_endB.xy, w2, uv2);
        float ph = a_meta.y;

        float arc = sin(PI * s) * (2.6 * sin(u_omega + ph - 0.015 * pL.y) + 1.1 * sin(2.0 * u_omega + ph * 1.3));
        vec2 base = mix(pL, pR, s) + vec2(0.0, arc);
        tanDir = normalize((pR - pL) + vec2(1e-4, cos(PI * s) * 0.1));
        return base;
      }
    }

    void main() {
      float s = a_endA.w;
      float sideSign = a_meta.z;
      float widthPx = a_endB.w;

      vec2 tanDir;
      vec2 pos = evalRibbonPoint(s, tanDir);
      vec2 perp = vec2(-tanDir.y, tanDir.x);

      vec4 clip = toClip(pos);
      // Convert perp from artwork direction into screen pixel offset
      vec2 clipPerp = normalize(perp * u_viewRect.xy + vec2(1e-6));
      clip.xy += clipPerp * (sideSign * widthPx * u_invViewport * 2.0) * clip.w;

      v_across = sideSign;
      v_s = s;
      v_bright = a_meta.x;
      v_phase = a_meta.y;
      v_mode = a_meta.w;
      gl_Position = clip;
    }
  `;

  const RIBBON_FS = /* glsl */ `#version 300 es
    precision highp float;
    precision highp int;
    #define PI 3.14159265359
    in float v_across;
    in float v_s;
    in float v_bright;
    in float v_phase;
    in float v_mode;

    uniform float u_omega;
    out vec4 outColor;

    void main() {
      float crossFade = exp(-3.4 * v_across * v_across);
      if (v_mode < 0.5) {
        // Feathery edge hair: icy cyan-blue base -> luminous white-blue tip, smooth taper
        float lengthFade = smoothstep(0.0, 0.12, v_s) * pow(1.0 - v_s, 1.15);
        float shimmer = 0.78 + 0.28 * sin(u_omega + v_phase - 3.2 * v_s);
        vec3 baseBlue = vec3(0.42, 0.78, 1.00);
        vec3 tipWhite = vec3(0.88, 0.96, 1.00);
        vec3 col = mix(baseBlue, tipWhite, smoothstep(0.15, 0.85, v_s));
        float a = crossFade * lengthFade * v_bright * shimmer * 0.88;
        if (a < 0.01) discard;
        outColor = vec4(col, a);
      } else {
        // Horizontal point-line: delicate shimmering filament trail bridging parts
        float endFade = sin(PI * clamp(v_s, 0.02, 0.98));
        float pulse = 0.62 + 0.38 * sin(u_omega * 2.0 - 4.5 * v_s + v_phase);
        float travelGlint = 0.28 * pow(max(0.0, sin(u_omega - 5.2 * v_s + v_phase * 2.0)), 4.0);
        vec3 lineCol = mix(vec3(0.66, 0.80, 0.96), vec3(0.86, 0.96, 1.00), pulse);
        float a = crossFade * (0.30 + 0.70 * endFade) * v_bright * (pulse * 0.58 + travelGlint);
        if (a < 0.008) discard;
        outColor = vec4(lineCol, a);
      }
    }
  `;

  function compileShader(type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(sh));
    }
    return sh;
  }

  function createProgram(vsSrc, fsSrc) {
    const p = gl.createProgram();
    gl.attachShader(p, compileShader(gl.VERTEX_SHADER, vsSrc));
    gl.attachShader(p, compileShader(gl.FRAGMENT_SHADER, fsSrc));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(p));
    }
    return p;
  }

  const meshProg = createProgram(MESH_VS, MESH_FS);
  const ribbonProg = createProgram(RIBBON_VS, RIBBON_FS);

  // Build subdivided deformable grid mesh for a layer bounding box
  function createLayerMesh(meta, cols = 20, rows = 20) {
    const verts = [];
    const indices = [];
    for (let r = 0; r <= rows; r++) {
      const v = r / rows;
      const y = meta.y + v * meta.h;
      for (let c = 0; c <= cols; c++) {
        const u = c / cols;
        const x = meta.x + u * meta.w;
        verts.push(x, y, u, v);
      }
    }
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const i0 = r * (cols + 1) + c;
        const i1 = i0 + 1;
        const i2 = i0 + (cols + 1);
        const i3 = i2 + 1;
        indices.push(i0, i2, i1, i1, i2, i3);
      }
    }
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 16, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 16, 8);

    const ebo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ebo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(indices), gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    return { vao, count: indices.length };
  }

  // Build static VBO for all 3,213 hair filaments + 950 horizontal point-lines (+ micro-lines)
  function createRibbonGeometry() {
    const verts = [];
    const indices = [];
    let vBase = 0;

    function pushRibbonSegment(a0, b0, m0, a1, b1, m1) {
      // 4 vertices (2 at s0 +-side, 2 at s1 +-side)
      verts.push(
        a0[0], a0[1], a0[2], a0[3], b0[0], b0[1], b0[2], b0[3], m0[0], m0[1], -1, m0[3],
        a0[0], a0[1], a0[2], a0[3], b0[0], b0[1], b0[2], b0[3], m0[0], m0[1], +1, m0[3],
        a1[0], a1[1], a1[2], a1[3], b1[0], b1[1], b1[2], b1[3], m1[0], m1[1], -1, m1[3],
        a1[0], a1[1], a1[2], a1[3], b1[0], b1[1], b1[2], b1[3], m1[0], m1[1], +1, m1[3]
      );
      indices.push(vBase, vBase + 1, vBase + 2, vBase + 2, vBase + 1, vBase + 3);
      vBase += 4;
    }

    // Deterministic seeded PRNG for consistent shimmer phases
    let seed = 1337;
    const rand = () => {
      seed = (seed * 16807) % 2147483647;
      return (seed - 1) / 2147483646;
    };

    // 1. Hair filaments (4 segments per hair for smooth curvature)
    const HAIR_SEGS = 4;
    for (const h of rig.hairs) {
      const pid = PART_ID[h.part];
      if (pid === undefined) continue;
      const [hx, hy, nx, ny, len, bright] = h.d;
      const ph = rand() * Math.PI * 2.0;
      const w = 0.85 + rand() * 0.65;
      for (let k = 0; k < HAIR_SEGS; k++) {
        const s0 = k / HAIR_SEGS;
        const s1 = (k + 1) / HAIR_SEGS;
        pushRibbonSegment(
          [hx, hy, pid, s0], [nx, ny, len, w], [bright, ph, 0, 0],
          [hx, hy, pid, s1], [nx, ny, len, w], [bright, ph, 0, 0]
        );
      }
    }

    // 2. Horizontal point-lines (4 segments per line)
    const LINE_SEGS = 4;
    for (const ln of rig.point_lines) {
      const [x1, y1, x2, y2, lp, rp, bright] = ln;
      const pidL = PART_ID[lp] ?? 0;
      const pidR = PART_ID[rp] ?? 0;
      const ph = rand() * Math.PI * 2.0;
      const w = 0.8 + rand() * 0.55;
      for (let k = 0; k < LINE_SEGS; k++) {
        const s0 = k / LINE_SEGS;
        const s1 = (k + 1) / LINE_SEGS;
        pushRibbonSegment(
          [x1, y1, pidL, s0], [x2, y2, pidR, w], [bright, ph, 0, 1],
          [x1, y1, pidL, s1], [x2, y2, pidR, w], [bright, ph, 0, 1]
        );
      }
    }

    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 48, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 48, 16);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 48, 32);

    const ebo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ebo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(indices), gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    return { vao, count: indices.length };
  }

  function loadTextureFromDataUrl(dataUrl) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        const tex = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        resolve(tex);
      };
      img.onerror = reject;
      img.src = dataUrl;
    });
  }

  // Ordered draw list (back-to-front botanical Z-order)
  // Notice: UL behind MR (so MR Petal 5 sits cleanly over UL Petal 2)
  const drawDefs = [
    { id: PART_ID.stems, meta: rig.stems, cols: 24, rows: 42 },
    { id: PART_ID.top_bud, meta: rig.top_bud, cols: 12, rows: 16 },
    { id: PART_ID.drooping_bell, meta: rig.drooping_bell, cols: 18, rows: 22 },
  ];

  // Add each flower: throat -> 6 petals -> stamens (UL, LL, MR so MR overlaps UL cleanly)
  for (const fname of ["ul", "ll", "mr"]) {
    const fl = rig.flowers[fname];
    drawDefs.push({ id: PART_ID[`${fname}_throat`], meta: fl.throat, cols: 12, rows: 12 });
    // Draw petals
    fl.petals.forEach((pm) => {
      drawDefs.push({ id: PART_ID[pm.id], meta: pm, cols: 22, rows: 22 });
    });
    drawDefs.push({ id: PART_ID[`${fname}_stamens`], meta: fl.stamens, cols: 20, rows: 20 });
  }

  let drawLayers = [];
  let ribbonGeo = null;

  function computeViewRect() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2.0);
    const w = Math.floor(window.innerWidth * dpr);
    const h = Math.floor(window.innerHeight * dpr);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    gl.viewport(0, 0, w, h);

    // Fit ART_W x ART_H inside viewport preserving exact aspect ratio with clean 6% breathing margin
    const artAspect = ART_W / ART_H;
    const viewAspect = w / Math.max(1, h);
    let sx, sy;
    if (viewAspect > artAspect) {
      sy = 1.88 / ART_H;
      sx = (1.88 * (artAspect / viewAspect)) / ART_W;
    } else {
      sx = 1.88 / ART_W;
      sy = (1.88 * (viewAspect / artAspect)) / ART_H;
    }
    // Flip Y so artwork top=0 maps to +Y clip
    const scaleX = sx;
    const scaleY = -sy;
    const offX = -ART_W * 0.5 * scaleX;
    const offY = -ART_H * 0.5 * scaleY;
    return { w, h, rect: [scaleX, scaleY, offX, offY] };
  }

  function bindKinematicsUniforms(prog, omega, view) {
    gl.uniform1f(gl.getUniformLocation(prog, "u_omega"), omega);
    gl.uniform2f(gl.getUniformLocation(prog, "u_artSize"), ART_W, ART_H);
    gl.uniform4fv(gl.getUniformLocation(prog, "u_viewRect"), view.rect);
    gl.uniform2fv(gl.getUniformLocation(prog, "u_center"), uCenter);
    gl.uniform2fv(gl.getUniformLocation(prog, "u_tip"), uTip);
    gl.uniform4fv(gl.getUniformLocation(prog, "u_params"), uParams);
  }

  function renderAtTime(timeSec) {
    const view = computeViewRect();
    const omega = 2.0 * Math.PI * ((timeSec % LOOP_SECONDS) / LOOP_SECONDS);

    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    // 1. Draw botanical deformable meshes
    gl.useProgram(meshProg);
    bindKinematicsUniforms(meshProg, omega, view);
    const locPartId = gl.getUniformLocation(meshProg, "u_partId");
    const locTex = gl.getUniformLocation(meshProg, "u_tex");
    gl.activeTexture(gl.TEXTURE0);
    gl.uniform1i(locTex, 0);

    for (const layer of drawLayers) {
      gl.uniform1i(locPartId, layer.id);
      gl.bindTexture(gl.TEXTURE_2D, layer.tex);
      gl.bindVertexArray(layer.mesh.vao);
      gl.drawElements(gl.TRIANGLES, layer.mesh.count, gl.UNSIGNED_SHORT, 0);
    }

    // 2. Draw dynamic hair filaments & horizontal point-lines
    gl.useProgram(ribbonProg);
    bindKinematicsUniforms(ribbonProg, omega, view);
    gl.uniform2f(gl.getUniformLocation(ribbonProg, "u_invViewport"), 1.0 / view.w, 1.0 / view.h);
    gl.bindVertexArray(ribbonGeo.vao);
    gl.drawElements(gl.TRIANGLES, ribbonGeo.count, gl.UNSIGNED_INT, 0);
    gl.bindVertexArray(null);
  }

  async function init() {
    const textures = await Promise.all(
      drawDefs.map((d) => loadTextureFromDataUrl(bundle.images[d.meta.file]))
    );
    drawLayers = drawDefs.map((d, idx) => ({
      id: d.id,
      tex: textures[idx],
      mesh: createLayerMesh(d.meta, d.cols, d.rows),
    }));
    ribbonGeo = createRibbonGeometry();

    // Check optional ?t=<sec> query parameter for deterministic frame inspection
    const params = new URLSearchParams(window.location.search);
    if (params.has("t")) {
      const fixedT = parseFloat(params.get("t")) || 0;
      renderAtTime(fixedT);
      window.__LILY_RENDERED = true;
      return;
    }

    // Expose inspection helper without adding any UI
    window.__renderLilyAt = (t) => renderAtTime(t);

    let startMs = null;
    function tick(nowMs) {
      if (startMs === null) startMs = nowMs;
      const elapsedSec = (nowMs - startMs) * 0.001;
      renderAtTime(elapsedSec);
      requestAnimationFrame(tick);
    }
    window.addEventListener("resize", () => computeViewRect());
    requestAnimationFrame(tick);
  }

  init().catch((err) => console.error(err));
})();

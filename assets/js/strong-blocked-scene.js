/* ==========================================================================
   Strong, but Blocked (ai-demo.html): the 3D picture. WebGL 2, no library.
   It draws the saved mesh with the colors and the movement it is given, and it
   turns a drag of the arrow into a force. It calculates no stress itself.

   1. Vectors and a camera that turns around the part
   2. Shapes: the surface with sharp edges kept sharp, tube, washers, arrows
   3. Drawing. Nothing is drawn while nothing changes.
   4. The stage: canvas, labels, force handle, mouse, touch and keys

   Units are mm. x points out of the wall, y to the right when you face the
   wall, z up.
   ========================================================================== */
(function (root, factory) {
  'use strict';
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.StrongBlockedScene = factory();
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  /* Light to dark, evenly: readable without telling red from green. Nothing: ivory. The limit: deep purple. */
  var RAMP = [[0, 0xf3f1ea], [0.07, 0xfcecc4], [0.18, 0xfecf92], [0.32, 0xfe9f6d], [0.46, 0xf7705c], [0.6, 0xde4968], [0.72, 0xb73779], [0.83, 0x8c2981], [0.92, 0x641a80], [1, 0x3b0f70]];
  var ARROW = 2.7; /* mm of arrow for each N */
  var START = { yaw: -0.86, pitch: 0.3, size: 180, at: [30, 0, 0] };
  var VIEWS = { start: START, front: { yaw: -0.0001, pitch: 0.0001, size: 190, at: [15, 0, 0] }, side: { yaw: -Math.PI / 2, pitch: 0.0001, size: 190, at: [34, 0, 0] } };

  /* ---- 1. Vectors and camera -------------------------------------------------- */
  function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function add(a, b, k) { return [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k]; }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
  function size(a) { return Math.sqrt(dot(a, a)); }
  function unit(a) { var s = size(a) || 1; return [a[0] / s, a[1] / s, a[2] / s]; }

  /* The picture is at least "size" mm high and nine tenths of that wide. */
  function look(c, w, h) {
    var tan = Math.tan(0.23), aspect = w / h, d = c.size / 2 / tan * Math.max(1, 0.9 / aspect);
    var back = [Math.cos(c.pitch) * Math.cos(c.yaw), Math.cos(c.pitch) * Math.sin(c.yaw), Math.sin(c.pitch)];
    var eye = add(c.at, back, d), right = [-Math.sin(c.yaw), Math.cos(c.yaw), 0], up = cross(back, right);
    var near = Math.max(4, d - 260), far = d + 900, f = 1 / tan, a = (far + near) / (near - far), b = 2 * far * near / (near - far), m = new Float32Array(16);
    for (var i = 0; i < 3; i++) { m[4 * i] = f / aspect * right[i]; m[4 * i + 1] = f * up[i]; m[4 * i + 2] = a * back[i]; m[4 * i + 3] = -back[i]; }
    m[12] = -f / aspect * dot(right, eye); m[13] = -f * dot(up, eye); m[14] = -a * dot(back, eye) + b; m[15] = dot(back, eye);
    return {
      m: m, eye: eye, right: right, up: up, back: back, w: w, h: h,
      point: function (p) {
        var x = m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12], y = m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13], q = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
        return [(x / q + 1) / 2 * w, (1 - y / q) / 2 * h];
      },
      ray: function (x, y) { return unit(add(add([-back[0], -back[1], -back[2]], right, (2 * x / w - 1) * tan * aspect), up, (1 - 2 * y / h) * tan)); }
    };
  }

  /* First hit of a ray with the triangles: { t, corners: [3 node numbers], weights } or null. */
  function hit(from, dir, pos, tri) {
    var best = Infinity, got = null;
    for (var i = 0; i < tri.length; i += 3) {
      var a = 3 * tri[i], b = 3 * tri[i + 1], c = 3 * tri[i + 2];
      var e1x = pos[b] - pos[a], e1y = pos[b + 1] - pos[a + 1], e1z = pos[b + 2] - pos[a + 2], e2x = pos[c] - pos[a], e2y = pos[c + 1] - pos[a + 1], e2z = pos[c + 2] - pos[a + 2];
      var px = dir[1] * e2z - dir[2] * e2y, py = dir[2] * e2x - dir[0] * e2z, pz = dir[0] * e2y - dir[1] * e2x, det = e1x * px + e1y * py + e1z * pz;
      if (det < 1e-9) continue; /* seen from behind */
      var tx = from[0] - pos[a], ty = from[1] - pos[a + 1], tz = from[2] - pos[a + 2], u = (tx * px + ty * py + tz * pz) / det;
      if (u < 0 || u > 1) continue;
      var qx = ty * e1z - tz * e1y, qy = tz * e1x - tx * e1z, qz = tx * e1y - ty * e1x, v = (dir[0] * qx + dir[1] * qy + dir[2] * qz) / det;
      if (v < 0 || u + v > 1) continue;
      var t = (e2x * qx + e2y * qy + e2z * qz) / det;
      if (t > 0 && t < best) { best = t; got = { t: t, corners: [tri[i], tri[i + 1], tri[i + 2]], weights: [1 - u - v, u, v] }; }
    }
    return got;
  }

  /* ---- 2. Shapes ----------------------------------------------------------------- */
  /* One vertex per node and smooth side: normals are averaged only over faces that nearly line up. */
  function surface(xyz, tri, degrees) {
    var n = tri.length / 3, nodes = xyz.length / 3, normal = new Float32Array(tri.length), i, j, k, least = Math.cos(degrees * Math.PI / 180);
    var first = new Int32Array(nodes).fill(-1), next = new Int32Array(tri.length), unitN = new Float32Array(tri.length);
    for (i = 0; i < n; i++) {
      var a = 3 * tri[3 * i], b = 3 * tri[3 * i + 1], c = 3 * tri[3 * i + 2];
      var x = cross([xyz[b] - xyz[a], xyz[b + 1] - xyz[a + 1], xyz[b + 2] - xyz[a + 2]], [xyz[c] - xyz[a], xyz[c + 1] - xyz[a + 1], xyz[c + 2] - xyz[a + 2]]), s = size(x) || 1;
      for (k = 0; k < 3; k++) { normal[3 * i + k] = x[k]; unitN[3 * i + k] = x[k] / s; j = 3 * i + k; next[j] = first[tri[j]]; first[tri[j]] = j; }
    }
    var index = new Uint32Array(tri.length), node = [], out = [], made = new Map();
    for (j = 0; j < tri.length; j++) {
      var f = 3 * Math.floor(j / 3), sum = [0, 0, 0];
      for (var e = first[tri[j]]; e !== -1; e = next[e]) {
        var g = 3 * Math.floor(e / 3);
        if (unitN[f] * unitN[g] + unitN[f + 1] * unitN[g + 1] + unitN[f + 2] * unitN[g + 2] >= least) for (k = 0; k < 3; k++) sum[k] += normal[g + k];
      }
      sum = unit(sum);
      var key = tri[j] + ':' + sum.map(function (v) { return Math.round(v * 60); }).join(','), at = made.get(key);
      if (at === undefined) { at = node.length; made.set(key, at); node.push(tri[j]); out.push(sum[0], sum[1], sum[2]); }
      index[j] = at;
    }
    return { node: new Uint32Array(node), normal: new Float32Array(out), index: index };
  }
  function flat() { return { p: [], n: [] }; }
  function face(s, a, b, c, na, nb, nc) { s.p.push.apply(s.p, a.concat(b, c)); s.n.push.apply(s.n, na.concat(nb || na, nc || na)); }
  function quad(s, a, b, c, d, n, m) { face(s, a, b, c, n, m || n, m || n); face(s, a, c, d, n, m || n, n); }
  function rounded(half, r, steps) {
    var out = [];
    [[1, 1], [-1, 1], [-1, -1], [1, -1]].forEach(function (q, i) {
      for (var k = 0; k <= steps; k++) { var t = (i + k / steps) * Math.PI / 2; out.push({ p: [q[0] * (half - r) + r * Math.cos(t), q[1] * (half - r) + r * Math.sin(t)], n: [Math.cos(t), Math.sin(t)] }); }
    });
    return out;
  }
  /* A pipe along x between two outlines. */
  function pipe(s, ring, x0, x1, cuts) {
    for (var c = 0; c < cuts; c++) for (var i = 0; i < ring.length; i++) {
      var a = ring[i], b = ring[(i + 1) % ring.length], u = x0 + (x1 - x0) * c / cuts, v = x0 + (x1 - x0) * (c + 1) / cuts;
      quad(s, [u].concat(a.p), [u].concat(b.p), [v].concat(b.p), [v].concat(a.p), [0].concat(a.n), [0].concat(b.n));
    }
  }
  function circle(y, z, r, n) { var out = []; for (var i = 0; i < n; i++) { var t = 2 * Math.PI * i / n; out.push({ p: [y + r * Math.cos(t), z + r * Math.sin(t)], n: [Math.cos(t), Math.sin(t)] }); } return out; }
  function cap(s, outer, inner, x, way) {
    outer.forEach(function (o, i) { var p = outer[(i + 1) % outer.length], a = inner[i], b = inner[(i + 1) % inner.length]; quad(s, [x].concat(a.p), [x].concat(o.p), [x].concat(p.p), [x].concat(b.p), [way, 0, 0]); });
  }

  /* A tube along a list of points, with a pointed end. */
  function sweep(s, path, r, head) {
    var n = 14, rings = [], last = path.length - 1, tip = path[last], dir = unit(sub(tip, path[last - 1])), base = add(tip, dir, -head);
    path = path.slice(0, last).filter(function (p) { return size(sub(tip, p)) > head; }).concat([base]);
    if (path.length < 2) path = [add(base, dir, -0.01), base];
    var side = unit(cross(dir, Math.abs(dir[2]) < 0.9 ? [0, 0, 1] : [0, 1, 0]));
    path.forEach(function (p, i) {
      var d = unit(sub(path[Math.min(i + 1, path.length - 1)], path[Math.max(i - 1, 0)])), u = unit(sub(side, [d[0] * dot(side, d), d[1] * dot(side, d), d[2] * dot(side, d)])), v = cross(d, u);
      side = u;
      rings.push([p, u, v]);
    });
    function on(q, t, radius) { var w = add([0, 0, 0], q[1], Math.cos(t)); w = add(w, q[2], Math.sin(t)); return [add(q[0], w, radius), w]; }
    for (var k = 0; k < n; k++) {
      var t = 2 * Math.PI * k / n, t2 = 2 * Math.PI * (k + 1) / n;
      for (var i = 0; i + 1 < rings.length; i++) { var a = on(rings[i], t, r), b = on(rings[i], t2, r), c = on(rings[i + 1], t2, r), d = on(rings[i + 1], t, r); quad(s, a[0], b[0], c[0], d[0], a[1], b[1]); }
      var e = on(rings[rings.length - 1], t, r * 2.7), f = on(rings[rings.length - 1], t2, r * 2.7), back = [-dir[0], -dir[1], -dir[2]];
      face(s, base, f[0], e[0], back); face(s, e[0], f[0], tip, unit(add(e[1], dir, 0.4)), unit(add(f[1], dir, 0.4)), unit(add(e[1], dir, 0.4)));
    }
  }
  /* Straight arrow for the three forces together; curved ones for the twist and the two bends. */
  function arrows(load, tip) {
    var s = flat(), f = load.slice(0, 3), n = size(f);
    if (n > 0.05) { var end = add(tip, f, ARROW), len = n * ARROW; sweep(s, [tip, end], 1.55, Math.min(9, len * 0.6)); }
    [[load[3] / 550, 27, [66, 0, 0], [0, 1, 0], [0, 0, 1]], [load[4] / 1600, 34, [58, 0, 0], [0, 0, 1], [1, 0, 0]], [load[5] / 1600, 34, [58, 0, 0], [1, 0, 0], [0, 1, 0]]].forEach(function (c) {
      if (Math.abs(c[0]) < 0.01) return;
      var path = [], sweepBy = Math.sign(c[0]) * (0.35 + 1.75 * Math.abs(c[0])), from = c[1] === 27 ? 0.9 : -sweepBy / 2;
      for (var i = 0; i <= 28; i++) { var t = from + sweepBy * i / 28; path.push(add(add(c[2], c[3], c[1] * Math.cos(t)), c[4], c[1] * Math.sin(t))); }
      sweep(s, path, 1.05, 6.5);
    });
    return s;
  }

  /* ---- 3. Drawing ------------------------------------------------------------------ */
  var HEAD = '#version 300 es\nprecision highp float;\n';
  var SHADERS = {
    part: [HEAD + 'in vec3 a_pos; in vec3 a_move; in vec3 a_normal; in float a_value; uniform mat4 u_m; uniform float u_factor; uniform float u_max; out vec3 v_n; out float v_value; void main(){ v_n = a_normal; v_value = a_value / u_max; gl_Position = u_m * vec4(a_pos + u_factor * a_move, 1.0); }',
      HEAD + 'in vec3 v_n; in float v_value; uniform sampler2D u_ramp; uniform vec3 u_back; uniform vec3 u_up; uniform vec3 u_plain; uniform float u_colored; out vec4 o; void main(){ vec3 n = normalize(v_n); vec3 key = normalize(u_back + 0.85 * u_up); float d = max(dot(n, key), 0.0); float face = max(dot(n, u_back), 0.0); vec3 c = u_colored > 0.5 ? texture(u_ramp, vec2(clamp(v_value, 0.0, 1.0) * 255.0 / 256.0 + 0.5 / 256.0, 0.5)).rgb : u_plain; float light = u_colored > 0.5 ? 0.86 + 0.1 * d + 0.04 * face : 0.7 + 0.27 * d + 0.1 * face; float shine = u_colored > 0.5 ? 0.0 : pow(max(dot(n, normalize(key + u_back)), 0.0), 40.0) * 0.1; o = vec4(min(c * light + shine, 1.0), 1.0); }'],
    line: [HEAD + 'in vec3 a_pos; in vec3 a_move; uniform mat4 u_m; uniform float u_factor; uniform float u_lift; void main(){ gl_Position = u_m * vec4(a_pos + u_factor * a_move, 1.0); gl_Position.z -= u_lift * gl_Position.w; }',
      HEAD + 'uniform vec4 u_color; out vec4 o; void main(){ o = u_color; }'],
    ghost: [HEAD + 'in vec3 a_pos; in vec3 a_normal; uniform mat4 u_m; out vec3 v_p; out vec3 v_n; void main(){ v_p = a_pos; v_n = a_normal; gl_Position = u_m * vec4(a_pos, 1.0); }',
      HEAD + 'in vec3 v_p; in vec3 v_n; uniform vec4 u_color; uniform vec3 u_eye; uniform vec2 u_fade; out vec4 o; void main(){ vec3 v = normalize(u_eye - v_p); float rim = 1.0 - abs(dot(normalize(v_n), v)); float a = u_color.a * (0.45 + 1.9 * rim * rim) * (1.0 - smoothstep(u_fade.x, u_fade.y, v_p.x)); o = vec4(u_color.rgb, a); }'],
    solid: [HEAD + 'in vec3 a_pos; in vec3 a_normal; uniform mat4 u_m; out vec3 v_n; void main(){ v_n = a_normal; gl_Position = u_m * vec4(a_pos, 1.0); }',
      HEAD + 'in vec3 v_n; uniform vec4 u_color; uniform vec3 u_back; uniform vec3 u_up; out vec4 o; void main(){ float d = max(dot(normalize(v_n), normalize(u_back + 0.8 * u_up)), 0.0); o = vec4(u_color.rgb * (0.68 + 0.42 * d), u_color.a); }'],
    wall: [HEAD + 'in vec3 a_pos; uniform mat4 u_m; out vec2 v_p; void main(){ v_p = a_pos.yz; gl_Position = u_m * vec4(a_pos, 1.0); }',
      HEAD + 'in vec2 v_p; uniform vec3 u_wall; uniform vec3 u_grid; uniform float u_shade; out vec4 o; float box(vec2 p, vec2 b){ vec2 q = abs(p) - b; return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0); } void main(){ float edge = 1.0 - smoothstep(0.55, 1.0, length(v_p / vec2(150.0, 170.0))); vec2 g = abs(fract(v_p / 20.0 + 0.5) - 0.5) * 20.0; vec2 w = fwidth(v_p); float line = max(1.0 - smoothstep(0.0, 1.2, g.x / w.x), 1.0 - smoothstep(0.0, 1.2, g.y / w.y)); float s = 1.0 - smoothstep(-6.0, 20.0, box(v_p - vec2(5.0, -7.0), vec2(29.0, 74.0))); vec3 c = mix(u_wall, u_grid, line * 0.5); c *= 1.0 - u_shade * s; o = vec4(c, edge); }'],
    /* the wall cut open, for views along it */
    slab: [HEAD + 'in vec3 a_pos; uniform mat4 u_m; out vec2 v_p; void main(){ v_p = a_pos.xz; gl_Position = u_m * vec4(a_pos, 1.0); }',
      HEAD + 'in vec2 v_p; uniform vec3 u_wall; uniform vec3 u_grid; uniform float u_alpha; out vec4 o; void main(){ float w = fwidth(v_p.x + v_p.y); float g = abs(fract((v_p.x + v_p.y) / 7.0) - 0.5) * 7.0; float line = 1.0 - smoothstep(0.45, 0.45 + w, g); float face = smoothstep(-1.6, -1.6 + w, v_p.x); vec3 c = mix(u_wall * 0.94, u_grid * 0.72, max(line * 0.8, face)); o = vec4(c, u_alpha * (1.0 - smoothstep(120.0, 168.0, abs(v_p.y)))); }']
  };
  var SLOTS = { a_pos: 0, a_normal: 1, a_move: 2, a_value: 3 };

  function rgb(hex) { return [(hex >> 16) / 255, (hex >> 8 & 255) / 255, (hex & 255) / 255]; }
  function ramp(t) {
    t = Math.max(0, Math.min(1, t));
    for (var i = 1; i < RAMP.length; i++) if (t <= RAMP[i][0]) {
      var k = (t - RAMP[i - 1][0]) / (RAMP[i][0] - RAMP[i - 1][0]), a = rgb(RAMP[i - 1][1]), b = rgb(RAMP[i][1]);
      return a.map(function (v, j) { return v + (b[j] - v) * k; });
    }
  }
  function css(t) { return 'rgb(' + ramp(t).map(function (v) { return Math.round(v * 255); }).join(',') + ')'; }
  function gradient(way) { return 'linear-gradient(' + way + ',' + RAMP.map(function (r) { return css(r[0]) + ' ' + r[0] * 100 + '%'; }).join(',') + ')'; }

  function painter(canvas) {
    var gl = canvas.getContext('webgl2', { antialias: true, alpha: true });
    if (!gl) return null;
    var programs = {}, sets = {}, ghosts = {}, uint = gl.UNSIGNED_INT;
    function shader(type, text) { var s = gl.createShader(type); gl.shaderSource(s, text); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(s)); return s; }
    Object.keys(SHADERS).forEach(function (name) {
      var p = gl.createProgram();
      gl.attachShader(p, shader(gl.VERTEX_SHADER, SHADERS[name][0])); gl.attachShader(p, shader(gl.FRAGMENT_SHADER, SHADERS[name][1]));
      Object.keys(SLOTS).forEach(function (a) { gl.bindAttribLocation(p, SLOTS[a], a); });
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error(gl.getProgramInfoLog(p));
      programs[name] = { p: p, at: {} };
    });
    var now;
    function use(name, values) {
      now = programs[name]; gl.useProgram(now.p);
      Object.keys(values).forEach(function (k) {
        if (!(k in now.at)) now.at[k] = gl.getUniformLocation(now.p, k);
        var v = values[k], l = now.at[k];
        if (typeof v === 'number') gl.uniform1f(l, v); else if (v.length === 16) gl.uniformMatrix4fv(l, false, v); else gl['uniform' + v.length + 'fv'](l, v);
      });
    }
    function buffer(data, target) { var b = gl.createBuffer(); gl.bindBuffer(target || gl.ARRAY_BUFFER, b); gl.bufferData(target || gl.ARRAY_BUFFER, data, gl.STATIC_DRAW); return b; }
    /* parts: { a_pos: [buffer, items], ... } */
    function vao(parts, index) {
      var v = gl.createVertexArray(); gl.bindVertexArray(v);
      Object.keys(parts).forEach(function (a) { gl.bindBuffer(gl.ARRAY_BUFFER, parts[a][0]); gl.enableVertexAttribArray(SLOTS[a]); gl.vertexAttribPointer(SLOTS[a], parts[a][1], gl.FLOAT, false, 0, 0); });
      if (index) gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, index);
      gl.bindVertexArray(null);
      return v;
    }
    function shape(s) { return { vao: vao({ a_pos: [buffer(new Float32Array(s.p)), 3], a_normal: [buffer(new Float32Array(s.n)), 3] }), n: s.p.length / 3 }; }
    var table = new Uint8Array(256 * 4);
    for (var i = 0; i < 256; i++) { var c = ramp(i / 255); for (var k = 0; k < 3; k++) table[4 * i + k] = Math.round(255 * c[k]); table[4 * i + 3] = 255; }
    gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 256, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, table);
    [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]].forEach(function (t) { gl.texParameteri(gl.TEXTURE_2D, t[0], t[1]); });

    /* id: a name; lines: { name: pairs of node numbers } */
    function mesh(id, xyz, tri, lines) {
      var s = surface(xyz, tri, 32), pos = new Float32Array(3 * s.node.length), i, k;
      for (i = 0; i < s.node.length; i++) for (k = 0; k < 3; k++) pos[3 * i + k] = xyz[3 * s.node[i] + k];
      var m = { node: s.node, n: s.index.length, nodes: xyz.length / 3, lines: {}, move: gl.createBuffer(), value: gl.createBuffer(), lineMove: gl.createBuffer(), moveData: new Float32Array(3 * s.node.length), valueData: new Float32Array(s.node.length) };
      gl.bindBuffer(gl.ARRAY_BUFFER, m.move); gl.bufferData(gl.ARRAY_BUFFER, m.moveData, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, m.value); gl.bufferData(gl.ARRAY_BUFFER, m.valueData, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, m.lineMove); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(xyz.length), gl.DYNAMIC_DRAW);
      m.vao = vao({ a_pos: [buffer(pos), 3], a_normal: [buffer(s.normal), 3], a_move: [m.move, 3], a_value: [m.value, 1] }, buffer(s.index, gl.ELEMENT_ARRAY_BUFFER));
      var points = buffer(xyz);
      Object.keys(lines).forEach(function (name) { m.lines[name] = { vao: vao({ a_pos: [points, 3], a_move: [m.lineMove, 3] }, buffer(new Uint32Array(lines[name]), gl.ELEMENT_ARRAY_BUFFER)), n: lines[name].length }; });
      sets[id] = m;
    }
    function results(id, move, value) {
      var m = sets[id], a = m.moveData, v = m.valueData;
      for (var i = 0; i < m.node.length; i++) { var j = m.node[i]; a[3 * i] = move[3 * j]; a[3 * i + 1] = move[3 * j + 1]; a[3 * i + 2] = move[3 * j + 2]; v[i] = value[j]; }
      gl.bindBuffer(gl.ARRAY_BUFFER, m.move); gl.bufferSubData(gl.ARRAY_BUFFER, 0, a);
      gl.bindBuffer(gl.ARRAY_BUFFER, m.value); gl.bufferSubData(gl.ARRAY_BUFFER, 0, v);
      gl.bindBuffer(gl.ARRAY_BUFFER, m.lineMove); gl.bufferSubData(gl.ARRAY_BUFFER, 0, move);
    }
    function context(g) {
      var t = flat(), o = rounded(g.tube.outer / 2, g.tube.outer_radius, 5), inner = rounded(g.tube.inner / 2, g.tube.inner_radius, 5), w = flat();
      pipe(t, o, g.tube.start_x, 240, 1); pipe(t, inner, g.tube.start_x, 240, 1); cap(t, o, inner, g.tube.start_x, -1);
      ghosts.tube = shape(t);
      var edge = []; [3, 9, 15, 21].forEach(function (i) { var p = o[i].p; for (var x = g.tube.start_x; x < 240; x += 6) edge.push([x].concat(p), [x + 6].concat(p)); });
      o.forEach(function (a, i) { edge.push([g.tube.start_x].concat(a.p), [g.tube.start_x].concat(o[(i + 1) % o.length].p)); });
      ghosts.edges = shape({ p: [].concat.apply([], edge), n: [].concat.apply([], edge.map(function () { return [0, 0, 1]; })) });
      g.bolts.z.forEach(function (z) {
        var x = g.plate.thickness + 0.05, ring = circle(0, z, g.bolts.washer / 2, 40), hole = circle(0, z, g.bolts.bore / 2 - 3, 40);
        pipe(w, ring, x, x + 2.4, 1); cap(w, ring, hole, x + 2.4, 1); pipe(w, hole, x, x + 2.4, 1);
      });
      ghosts.washers = shape(w);
      var wall = flat(); quad(wall, [-0.4, -150, -170], [-0.4, 150, -170], [-0.4, 150, 170], [-0.4, -150, 170], [1, 0, 0]); ghosts.wall = shape(wall);
      var slab = flat(); quad(slab, [-17, 0, -170], [-0.4, 0, -170], [-0.4, 0, 170], [-17, 0, 170], [0, 1, 0]); ghosts.slab = shape(slab);
    }
    var arrow = null;
    function setArrows(s) { if (arrow) { gl.deleteVertexArray(arrow.vao); arrow.buffers.forEach(function (b) { gl.deleteBuffer(b); }); } var p = buffer(new Float32Array(s.p)), n = buffer(new Float32Array(s.n)); arrow = { buffers: [p, n], vao: vao({ a_pos: [p, 3], a_normal: [n, 3] }), n: s.p.length / 3 }; }

    /* panes: [{ x, y, w, h (pixels, from the top), cam, mesh, lines, colored, max, factor, around }] */
    function draw(panes, look) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.disable(gl.SCISSOR_TEST); gl.clearColor(0, 0, 0, 0); gl.depthMask(true); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.depthFunc(gl.LEQUAL);
      panes.forEach(function (q) {
        gl.viewport(q.x, canvas.height - q.y - q.h, q.w, q.h);
        var M = q.cam.m, m = sets[q.mesh];
        gl.enable(gl.DEPTH_TEST); gl.enable(gl.BLEND);
        if (q.around && q.cam.eye[0] > 1) { gl.depthMask(false); use('wall', { u_m: M, u_wall: look.wall, u_grid: look.grid, u_shade: look.shade }); gl.bindVertexArray(ghosts.wall.vao); gl.drawArrays(gl.TRIANGLES, 0, ghosts.wall.n); gl.depthMask(true); }
        var along = 1 - Math.min(1, Math.max(0, (Math.abs(q.cam.back[0]) - 0.08) / 0.2));
        if (q.around && along > 0) { gl.depthMask(false); use('slab', { u_m: M, u_wall: look.wall, u_grid: look.grid, u_alpha: along }); gl.bindVertexArray(ghosts.slab.vao); gl.drawArrays(gl.TRIANGLES, 0, ghosts.slab.n); gl.depthMask(true); }
        gl.disable(gl.BLEND);
        use('part', { u_m: M, u_factor: q.factor, u_max: q.max, u_back: q.cam.back, u_up: q.cam.up, u_plain: look.plain, u_colored: q.colored ? 1 : 0 });
        gl.bindVertexArray(m.vao); gl.drawElements(gl.TRIANGLES, m.n, uint, 0);
        gl.enable(gl.BLEND); gl.depthMask(false);
        use('line', { u_m: M, u_factor: q.factor, u_lift: 0.0006, u_color: q.lines === 'mesh' ? look.mesh : look.line });
        gl.bindVertexArray(m.lines[q.lines].vao); gl.drawElements(gl.LINES, m.lines[q.lines].n, uint, 0);
        if (q.around) {
          use('ghost', { u_m: M, u_eye: q.cam.eye, u_color: look.metal, u_fade: [1000, 1001] });
          gl.bindVertexArray(ghosts.washers.vao); gl.drawArrays(gl.TRIANGLES, 0, ghosts.washers.n);
          use('ghost', { u_m: M, u_eye: q.cam.eye, u_color: look.tube.slice(0, 3).concat(look.tube[3] * q.tube), u_fade: [70, 210] });
          gl.bindVertexArray(ghosts.tube.vao); gl.drawArrays(gl.TRIANGLES, 0, ghosts.tube.n);
          use('ghost', { u_m: M, u_eye: q.cam.eye, u_color: look.edge.slice(0, 3).concat(look.edge[3] * q.tube), u_fade: [70, 210] });
          gl.bindVertexArray(ghosts.edges.vao); gl.drawArrays(gl.LINES, 0, ghosts.edges.n);
        }
        if (q.arrows && arrow && arrow.n) {
          gl.bindVertexArray(arrow.vao);
          gl.depthMask(true); gl.clear(gl.DEPTH_BUFFER_BIT); /* the arrow is always seen */
          use('solid', { u_m: M, u_color: look.arrow, u_back: q.cam.back, u_up: q.cam.up }); gl.drawArrays(gl.TRIANGLES, 0, arrow.n);
        }
        gl.depthMask(true); gl.bindVertexArray(null);
      });
    }
    return { mesh: mesh, results: results, context: context, arrows: setArrows, draw: draw, has: function (id) { return !!sets[id]; }, lost: function () { return gl.isContextLost(); } };
  }

  var LIGHT = { wall: rgb(0xe9edf2), grid: rgb(0xccd4de), shade: 0.17, plain: rgb(0xd8dfe8), line: [0.13, 0.1, 0.16, 0.5], mesh: [0.08, 0.16, 0.32, 0.55], metal: [0.35, 0.42, 0.5, 0.42], tube: [0.3, 0.42, 0.58, 0.085], edge: [0.2, 0.32, 0.5, 0.32], arrow: rgb(0x1b5fc4).concat(1) };
  var DARK = { wall: rgb(0x272c35), grid: rgb(0x3a414e), shade: 0.4, plain: rgb(0x8c9cb3), line: [0.06, 0.04, 0.1, 0.55], mesh: [0.03, 0.06, 0.14, 0.6], metal: [0.72, 0.79, 0.9, 0.3], tube: [0.62, 0.75, 0.95, 0.08], edge: [0.7, 0.82, 1, 0.3], arrow: rgb(0x6ea8ff).concat(1) };

  /* ---- 4. The stage ------------------------------------------------------------------- */
  function make(tag, cls, text) { var e = document.createElement(tag); if (cls) e.className = cls; if (text) e.textContent = text; return e; }
  function calm() { return window.matchMedia('(prefers-reduced-motion: reduce)').matches; }

  /* on: { force([fx, fy, fz], done), lost(), back() }. Returns null where WebGL 2 is missing. */
  function stage(E, on) {
    var el = make('div', 'sb-stage'), canvas = make('canvas', 'sb-stage__canvas'), over = make('div', 'sb-stage__over'), paint;
    try { paint = painter(canvas); } catch (e) { if (window.console) console.error(e); paint = null; }
    if (!paint) return null;
    var paper = make('canvas', 'sb-stage__paper'); paper.setAttribute('aria-hidden', 'true'); /* for print: a copy of the picture */
    canvas.tabIndex = 0; canvas.setAttribute('role', 'application'); canvas.setAttribute('aria-describedby', 'sb-said sb-keys');
    el.appendChild(canvas); el.appendChild(paper); el.appendChild(over);
    var tags = {};
    [['wall', 'Wall'], ['tube', 'Aluminum tube'], ['part', 'Printed bracket']].forEach(function (t) { tags[t[0]] = over.appendChild(make('span', 'sb-tag sb-tag--' + t[0], t[1])); tags[t[0]].setAttribute('aria-hidden', 'true'); });
    var peak = over.appendChild(make('span', 'sb-peak')), peakText = make('b'); peak.setAttribute('aria-hidden', 'true'); peak.appendChild(peakText); peak.appendChild(make('i'));
    var lead = over.insertBefore(make('span', 'sb-lead'), peak), side = null; lead.setAttribute('aria-hidden', 'true');
    var note = over.appendChild(make('span', 'sb-drawn')); note.setAttribute('aria-hidden', 'true');
    var probe = over.appendChild(make('span', 'sb-probe')); probe.setAttribute('aria-hidden', 'true'); probe.hidden = true;
    var grip = over.appendChild(make('button', 'sb-grip')), gripText = make('span', 'sb-grip__text'); grip.type = 'button'; grip.appendChild(make('i')); grip.appendChild(gripText);

    var cam = Object.assign({}, START, { at: START.at.slice() }), data, model, W = 0, H = 0, ratio = 1, asked = 0, state = null, panes = [], tween = 0, touched = false, bentNow = null, dirty = true;

    function theme() { var t = document.documentElement.getAttribute('data-theme'); return t === 'dark' || (!t && window.matchMedia('(prefers-color-scheme: dark)').matches) ? DARK : LIGHT; }
    function redraw() { if (!asked) asked = requestAnimationFrame(frame); }
    function measure() {
      var r = canvas.getBoundingClientRect(); if (!r.width || !r.height) return false;
      W = r.width; H = r.height; ratio = Math.min(2, window.devicePixelRatio || 1);
      var w = Math.round(W * ratio), h = Math.round(H * ratio);
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      return true;
    }
    function put(node, p, dx, dy) { node.style.transform = 'translate(' + Math.round(p[0] + (dx || 0)) + 'px,' + Math.round(p[1] + (dy || 0)) + 'px)'; }
    function inside(p, m) { return p[0] > m && p[0] < W - m && p[1] > m && p[1] < H - m; }
    function now(p, i) { var q = bentNow || model.xyz; return [q[3 * i], q[3 * i + 1], q[3 * i + 2]]; }
    function tipNow() { return state.result ? add([data.geometry.plug.tip_x, 0, 0], state.result.movement.tip, state.factor) : [data.geometry.plug.tip_x, 0, 0]; }

    function frame() {
      asked = 0;
      if (!state || !model || paint.lost() || !el.isConnected || !measure()) return;
      var stress = state.mode === 'stress', ids = stress ? ['h3p5'] : state.ids, n = ids.length, wide = W / n;
      if (stress && dirty) { paint.results('h3p5', state.result.move, state.result[state.measure]); paint.arrows(arrows(state.result.load, tipNow())); bentNow = E.bent(model, state.result, state.factor, bentNow); dirty = false; }
      var L = theme(), c = stress ? cam : Object.assign({}, cam, { size: cam.size * 1.02, at: [cam.at[0] - 12, cam.at[1], cam.at[2]] });
      panes = ids.map(function (id, i) { return { x: Math.round(i * wide * ratio), y: 0, w: Math.round(wide * ratio), h: canvas.height, left: i * wide, cam: look(c, wide, H), mesh: id, lines: stress ? 'crease' : 'mesh', colored: stress, max: state.max || 1, factor: stress ? state.factor : 0, around: stress, arrows: stress, tube: stress ? 1 / (1 + size(state.result.movement.tip) * state.factor / 5) : 1 }; });
      paint.draw(panes, L);
      over.hidden = !stress;
      if (stress) labels(panes[0].cam);
    }
    function labels(c) {
      var r = state.result, front = c.eye[0] > 20, small = W < 520, along = Math.abs(c.back[0]) < 0.15;
      /* what a label must not cover: [left, top, width, height, how bad] */
      var boxes = small ? [[0, 0, 215, 52, 9], [0, H - 50, 190, 50, 9]] : [[W - 240, 0, 240, 56, 9], [W - 240, H - 60, 240, 60, 9], [0, H - 60, 330, 60, 9]];
      var spot = { wall: along ? [-17, 0, 62] : [0, small ? 62 : 95, 62], tube: [110, 0, 19], part: small ? [7.8, 0, -76] : [7.8, -30, -40] };
      Object.keys(tags).forEach(function (k) {
        var p = c.point(spot[k]), ok = inside(p, 26) && (front || along || k !== 'wall');
        tags[k].hidden = !ok; if (!ok) return;
        /* whole labels only, and none under the buttons */
        var wide = tags[k].offsetWidth, x = k === 'wall' && along ? p[0] - wide - 6 : k !== 'part' ? p[0] : small ? p[0] - wide / 2 : p[0] - wide - 8, y = p[1] + (k === 'part' && small ? 10 : 0);
        x = Math.max(6, Math.min(W - wide - 6, x));
        if (!small && y < 60 && x + wide > W - 255) { if (k === 'wall') y = 62; else tags[k].hidden = true; }
        if (small && (k === 'tube' || y > H - 70)) tags[k].hidden = true; /* a phone has no room for it */
        if (k === 'wall' && [0, wide / 2, wide].some(function (dx) { return hit(c.eye, c.ray(x + dx, y + 10), bentNow, model.triangles); })) tags[k].hidden = true;
        if (tags[k].hidden) return;
        put(tags[k], [x, y]); boxes.push([x, y, wide, 21, 3]);
      });
      var v = r.peak[state.measure], at = now(null, v.node), q = c.point(at), to = sub(at, c.eye), d = size(to), h = hit(c.eye, unit(to), bentNow, model.triangles);
      peak.hidden = !(v.value > 0) || !inside(q, 4);
      peak.classList.toggle('is-behind', !!h && h.t < d - 1.2); put(peak, q);
      var f = r.load.slice(0, 3), n = size(f), end = c.point(add(tipNow(), f, ARROW));
      end = [Math.max(24, Math.min(W - 24, end[0])), Math.max(24, Math.min(H - 24, end[1]))];
      put(grip, end); grip.classList.toggle('is-left', end[0] > W - 150);
      gripText.textContent = n > 0.05 ? (touched ? '' : 'Drag me, ') + E.format(n, 'n') : 'Drag to push';
      grip.classList.toggle('is-new', !touched);
      boxes.push(gripBox(end).concat(20), [end[0] - 20, end[1] - 20, 40, 40, 20], [q[0] - 14, q[1] - 14, 28, 28, 20]);
      var from = c.point(tipNow()), steps = 8;
      if (n > 0.05) for (var i = 0; i < steps; i++) boxes.push([from[0] + (end[0] - from[0]) * i / steps - 7, from[1] + (end[1] - from[1]) * i / steps - 7, 14, 14, 4]);
      lead.hidden = peakText.hidden = peak.hidden || !!pull; /* during a drag the reading beside the picture shows it */
      if (!lead.hidden) { peakText.textContent = 'Peak ' + E.format(v.value, 'mpa'); beside(c, q, boxes); }
    }

    function gripBox(end) { var w = gripText.offsetWidth; return grip.classList.contains('is-left') ? [end[0] + 20 - w, end[1] - 44, w, 25] : [end[0] + 18, end[1] - 13, w, 25]; }
    function meets(a, b) { return a[0] < b[0] + b[2] && b[0] < a[0] + a[2] && a[1] < b[1] + b[3] && b[1] < a[1] + a[3]; }
    /* The peak label stands left or right of the part, joined to its ring by a line, and covers as little as it can. */
    function beside(c, q, boxes) {
      var g = data.geometry, xs = [], w = peakText.offsetWidth, tall = 25, best = null;
      [0, g.plug.root_x].forEach(function (x) { [-1, 1].forEach(function (y) { [-1, 1].forEach(function (z) { xs.push(c.point([x, y * g.plate.width / 2, z * g.plate.height / 2])[0]); }); }); });
      [-1, 1].forEach(function (y) { [-1, 1].forEach(function (z) { xs.push(c.point([g.plug.tip_x, y * g.plug.size / 2, z * g.plug.size / 2])[0]); }); });
      var ends = [Math.min.apply(null, xs) - w - 12, Math.max.apply(null, xs) + 12];
      ends.forEach(function (x0, k) {
        for (var i = 0; i < 9; i++) {
          var dy = Math.ceil(i / 2) * (i % 2 ? -34 : 34), x = Math.max(6, Math.min(W - w - 6, x0)), y = Math.max(6, Math.min(H - tall - 6, q[1] - tall / 2 + dy)), box = [x, y, w, tall];
          var cost = Math.abs(x + w / 2 - q[0]) / 60 + Math.abs(y + tall / 2 - q[1]) / 40 + Math.abs(x - x0) / 30 + (side === k + ':' + i ? 0 : 0.7);
          boxes.forEach(function (b) { if (meets(box, b)) cost += b[4]; });
          if (!best || cost < best.cost) best = { cost: cost, x: x, y: y, name: k + ':' + i };
        }
      });
      side = best.name;
      peakText.style.transform = 'translate(' + Math.round(best.x - q[0]) + 'px,' + Math.round(best.y - q[1]) + 'px)';
      var to = [Math.max(best.x, Math.min(best.x + w, q[0])), best.y + tall / 2], dx = to[0] - q[0], dy = to[1] - q[1], long = Math.hypot(dx, dy);
      lead.style.width = Math.max(0, long - 8) + 'px';
      lead.style.transform = 'translate(' + (q[0] + dx / (long || 1) * 8) + 'px,' + (q[1] + dy / (long || 1) * 8) + 'px) rotate(' + Math.atan2(dy, dx) + 'rad)';
    }

    /* the camera moves by itself only when a button asks for it */
    function glide(to) {
      cancelAnimationFrame(tween); tween = 0;
      var from = Object.assign({}, cam, { at: cam.at.slice() }), t0 = null, yaw = to.yaw === undefined ? cam.yaw : to.yaw;
      from.yaw -= 2 * Math.PI * Math.round((from.yaw - yaw) / (2 * Math.PI));
      function at(k) { ['yaw', 'pitch', 'size'].forEach(function (x) { if (to[x] !== undefined) cam[x] = from[x] + (to[x] - from[x]) * k; }); if (to.at) cam.at = from.at.map(function (v, i) { return v + (to.at[i] - v) * k; }); redraw(); }
      if (calm()) { at(1); return; }
      (function step(t) { if (t0 === null) t0 = t || performance.now(); var k = Math.min(1, ((t || t0) - t0) / 420); at(1 - Math.pow(1 - k, 3)); if (k < 1) tween = requestAnimationFrame(step); else tween = 0; }());
    }
    function turn(dx, dy) { cancelAnimationFrame(tween); cam.yaw -= dx * 0.009; cam.pitch = Math.max(-1.45, Math.min(1.45, cam.pitch + dy * 0.009)); redraw(); }
    function zoom(k) { cancelAnimationFrame(tween); cam.size = Math.max(45, Math.min(320, cam.size * k)); redraw(); }

    /* Mouse: drag turns. One finger: sideways turns, up and down still scrolls the page. Two fingers: turn, tilt and zoom. */
    var held = {}, last = null, moved = 0;
    function middle() { var k = Object.keys(held), a = held[k[0]], b = held[k[1]] || a; return { x: (a[0] + b[0]) / 2, y: (a[1] + b[1]) / 2, d: Math.hypot(a[0] - b[0], a[1] - b[1]), n: k.length }; }
    canvas.addEventListener('pointerdown', function (ev) { if (ev.button) return; held[ev.pointerId] = [ev.clientX, ev.clientY]; last = middle(); moved = 0; probe.hidden = true; try { canvas.setPointerCapture(ev.pointerId); } catch (e) { /* gone already */ } });
    canvas.addEventListener('pointermove', function (ev) {
      if (held[ev.pointerId] && ev.pointerType === 'mouse' && !ev.buttons) held = {};
      if (!held[ev.pointerId]) { if (ev.pointerType === 'mouse') read(ev); return; }
      held[ev.pointerId] = [ev.clientX, ev.clientY];
      var m = middle(), dx = m.x - last.x, dy = m.y - last.y;
      moved += Math.abs(dx) + Math.abs(dy);
      turn(dx, ev.pointerType === 'touch' && m.n < 2 ? 0 : dy);
      if (m.n > 1 && m.d && last.d) zoom(last.d / m.d);
      last = m;
    });
    function let_go(ev) { if (!held[ev.pointerId]) return; delete held[ev.pointerId]; if (Object.keys(held).length) last = middle(); else if (ev.type === 'pointerup' && moved < 5) read(ev); }
    canvas.addEventListener('pointerup', let_go); canvas.addEventListener('pointercancel', let_go); canvas.addEventListener('lostpointercapture', let_go);
    function release() { held = {}; last = null; pull = null; el.classList.remove('is-pulling'); }
    canvas.addEventListener('pointerleave', function (ev) { if (ev.pointerType === 'mouse') probe.hidden = true; });
    canvas.addEventListener('touchmove', function (ev) { if (ev.touches.length > 1 && ev.cancelable) ev.preventDefault(); }, { passive: false });
    /* the wheel scrolls the page; with Ctrl, or a pinch on a touchpad, it zooms */
    canvas.addEventListener('wheel', function (ev) { if (!ev.ctrlKey && !ev.metaKey) return; ev.preventDefault(); zoom(Math.exp(Math.max(-60, Math.min(60, ev.deltaY)) * 0.006)); }, { passive: false });
    canvas.addEventListener('keydown', function (ev) {
      if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
      var k = { ArrowLeft: [-14, 0], ArrowRight: [14, 0], ArrowUp: [0, -14], ArrowDown: [0, 14] }[ev.key];
      if (k) turn(k[0], k[1]); else if (ev.key === '+' || ev.key === '=') zoom(0.88); else if (ev.key === '-') zoom(1.14); else if (ev.key === '0' || ev.key === 'Home') glide(START); else return;
      ev.preventDefault();
    });
    /* the value under the pointer */
    function read(ev) {
      if (!state || state.mode !== 'stress' || !panes.length) return;
      var r = canvas.getBoundingClientRect(), x = ev.clientX - r.left, y = ev.clientY - r.top, c = panes[0].cam, h = bentNow && hit(c.eye, c.ray(x, y), bentNow, model.triangles);
      probe.hidden = !h; if (!h) return;
      var v = state.result[state.measure], s = h.corners.reduce(function (a, n, i) { return a + v[n] * h.weights[i]; }, 0);
      probe.textContent = E.format(s, 'mpa'); probe.classList.toggle('is-left', x > W - 110);
      var w = probe.offsetWidth, box = [x > W - 110 ? x - 88 : x + 14, y + 16, w, 26], end = c.point(add(tipNow(), state.result.load.slice(0, 3), ARROW)), g = gripBox(end);
      put(probe, [x, meets(box, g) ? g[1] - 46 : y]);
    }

    /* The end of the arrow follows the pointer on an upright plane that faces the viewer. */
    var pull = null;
    function ground(ev) {
      var r = canvas.getBoundingClientRect(), c = panes[0].cam, d = c.ray(ev.clientX - r.left - pull.dx, ev.clientY - r.top - pull.dy), n = Math.abs(c.back[2]) > 0.9 ? [0, 0, 1] : unit([c.back[0], c.back[1], 0]), k = dot(d, n);
      if (Math.abs(k) < 0.05) return;
      var p = add(c.eye, d, dot(sub(pull.at, c.eye), n) / k), f = [0, 1, 2].map(function (i) { return (p[i] - pull.tip[i]) / ARROW; }), s = size(f), big;
      if (s > 20) { f = f.map(function (v) { return v * 20 / s; }); s = 20; }
      big = Math.max.apply(null, f.map(Math.abs));
      if (big > 0.985 * s) f = f.map(function (v) { return Math.abs(v) === big ? Math.sign(v) * s : 0; }); /* nearly straight is straight */
      return f.map(function (v) { return Math.trunc(v * 10 + Math.sign(v) * 1e-6) / 10 || 0; });
    }
    grip.addEventListener('pointerdown', function (ev) {
      if (ev.button || !state || !panes.length) return;
      ev.preventDefault(); grip.focus({ preventScroll: true }); grip.setPointerCapture(ev.pointerId);
      var tip = [data.geometry.plug.tip_x, 0, 0], at = add(tip, state.result.load.slice(0, 3), ARROW), p = panes[0].cam.point(at), r = canvas.getBoundingClientRect();
      pull = { id: ev.pointerId, tip: tip, at: at, dx: ev.clientX - r.left - p[0], dy: ev.clientY - r.top - p[1], f: null }; touched = true; probe.hidden = true; el.classList.add('is-pulling'); redraw();
    });
    grip.addEventListener('pointermove', function (ev) { if (!pull || ev.pointerId !== pull.id) return; if (ev.pointerType === 'mouse' && !ev.buttons) { end(ev); return; } var f = ground(ev); if (f) { pull.f = f; on.force(f, false); } });
    function end(ev) { if (!pull || ev.pointerId !== pull.id) return; var f = pull.f; pull = null; el.classList.remove('is-pulling'); if (f) on.force(f, true); else redraw(); }
    grip.addEventListener('pointerup', end); grip.addEventListener('pointercancel', end); grip.addEventListener('lostpointercapture', end);
    grip.addEventListener('keydown', function (ev) {
      var k = { ArrowLeft: [1, -1], ArrowRight: [1, 1], ArrowUp: [2, 1], ArrowDown: [2, -1], PageUp: [0, 1], PageDown: [0, -1] }[ev.key], f = state && state.result.load.slice(0, 3);
      if (!k || !f || ev.ctrlKey || ev.metaKey || ev.altKey) return;
      ev.preventDefault(); touched = true;
      f[k[0]] = Math.max(-20, Math.min(20, f[k[0]] + k[1] * (ev.shiftKey ? 5 : 1)));
      on.force(f.map(function (v) { return Math.round(v * 10) / 10; }), true);
    });

    canvas.addEventListener('webglcontextlost', function (ev) { ev.preventDefault(); on.lost(); });
    canvas.addEventListener('webglcontextrestored', function () { try { paint = painter(canvas); build(); on.back(); } catch (e) { if (window.console) console.error(e); } });
    if (window.ResizeObserver) new ResizeObserver(redraw).observe(canvas); else window.addEventListener('resize', redraw);
    new MutationObserver(redraw).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

    function build() {
      paint.context(data.geometry);
      paint.mesh('h3p5', model.xyz, model.triangles, { crease: E.creases({ xyz: model.xyz, faces: model.triangles }, 30), mesh: E.outline(model.faces) });
      dirty = true;
      if (state) ready(state);
    }
    function ready(s) { (s.ids || []).forEach(function (id) { if (!paint.has(id)) paint.mesh(id, model.meshes[id].xyz, model.meshes[id].faces, { mesh: E.outline(model.meshes[id].faces) }); }); }
    return {
      el: el, canvas: canvas,
      model: function (d, m) { data = d; model = m; build(); },
      /* s: { mode: 'stress', result, measure, max, factor, note: [lines] } or { mode: 'mesh', ids } */
      show: function (s) { if (state && state.mode !== s.mode) { probe.hidden = true; release(); } state = s; dirty = true; var t = s.note || []; note.hidden = !t.length; if (note.dataset.t !== t.join('|')) { note.dataset.t = t.join('|'); note.textContent = ''; t.forEach(function (x) { note.appendChild(make('span', '', x)); }); } canvas.setAttribute('aria-label', s.label); grip.setAttribute('aria-label', s.grip || ''); ready(s); redraw(); },
      view: function (name) { glide(Object.assign({}, VIEWS[name], { at: VIEWS[name].at.slice() })); },
      zoom: function (k) { glide({ size: Math.max(45, Math.min(320, cam.size * k)) }); },
      release: release,
      print: function () { frame(); if (!canvas.width || !canvas.height) return; paper.width = canvas.width; paper.height = canvas.height; paper.getContext('2d').drawImage(canvas, 0, 0); },
      lost: function () { return paint.lost(); }
    };
  }

  return { stage: stage, gradient: gradient, css: css, ramp: ramp, look: look, hit: hit, surface: surface, arrows: arrows };
}));

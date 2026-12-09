// Ошибки слоёв на 1/4 кадра: «камера» — B(x) против A(x − d), «стоит» —
// B(x) против A(x).

@group(0) @binding(0) var prev: texture_2d<f32>;
@group(0) @binding(1) var cur: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> pan: Pan;
@group(0) @binding(3) var err: texture_storage_2d<rg32float, write>;

fn bilinear(p: vec2f) -> f32 {
  let size = vec2i(textureDimensions(prev));
  let q = clamp(p, vec2f(0.0), vec2f(size - 1));
  let base = vec2i(floor(q));
  let f = q - floor(q);
  let far = min(base + 1, size - 1);
  let top = mix(textureLoad(prev, base, 0).r, textureLoad(prev, vec2i(far.x, base.y), 0).r, f.x);
  let bottom = mix(textureLoad(prev, vec2i(base.x, far.y), 0).r, textureLoad(prev, far, 0).r, f.x);
  return mix(top, bottom, f.y);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= textureDimensions(cur))) {
    return;
  }
  let p = vec2i(id.xy);
  let b = textureLoad(cur, p, 0).r;
  let cam = abs(b - bilinear(vec2f(p) - pan.dpx * 0.25));
  let still = abs(b - textureLoad(prev, p, 0).r);
  textureStore(err, id.xy, vec4f(cam, still, 0.0, 0.0));
}

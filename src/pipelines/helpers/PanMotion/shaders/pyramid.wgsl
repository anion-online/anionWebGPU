// Пирамида яркости: нулевой уровень — яркость кадра пиксель в пиксель,
// следующие — среднее 2×2 предыдущего.

override FROM_RGB: bool = false;

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= textureDimensions(dst))) {
    return;
  }
  let p = vec2i(id.xy);
  if (FROM_RGB) {
    let c = textureLoad(src, p, 0);
    textureStore(dst, id.xy, vec4f(dot(c.rgb, vec3f(0.299, 0.587, 0.114)), 0.0, 0.0, 0.0));
    return;
  }
  let q = p * 2;
  let sum = textureLoad(src, q, 0).r + textureLoad(src, q + vec2i(1, 0), 0).r
    + textureLoad(src, q + vec2i(0, 1), 0).r + textureLoad(src, q + vec2i(1, 1), 0).r;
  textureStore(dst, id.xy, vec4f(sum * 0.25, 0.0, 0.0, 0.0));
}

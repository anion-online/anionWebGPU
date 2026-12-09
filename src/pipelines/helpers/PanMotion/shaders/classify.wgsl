// Карта слоёв на 1/4 кадра (среднее ошибок в окне 3×3, ~12 px кадра): 1 —
// едет с камерой, 2 — стоит
// (надписи, рамки), 0 — другое. Считает пиксели слоя «камера» — те, что
// сдвигу камеры не противоречат, в том числе плоские (небо, заливка).

@group(0) @binding(0) var err: texture_2d<f32>;
@group(0) @binding(1) var cls: texture_storage_2d<r32uint, write>;
@group(0) @binding(2) var<storage, read_write> pan: Pan;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> count: atomic<u32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) lid: u32) {
  let size = vec2i(textureDimensions(err));
  let p = vec2i(id.xy);
  if (all(p < size)) {
    var e = vec2f(0.0);
    for (var y = -1; y <= 1; y++) {
      for (var x = -1; x <= 1; x++) {
        e += textureLoad(err, clamp(p + vec2i(x, y), vec2i(0), size - 1), 0).rg;
      }
    }
    e /= 9.0;
    // «Стоит» — только с явным перевесом: сдвиг камеры не подходит вдвое, а
    // неподвижность подходит с запасом. На 1/4 кадра медленная панорама —
    // доли пикселя карты, и неподвижность подходит почти так же, а сдвинуть
    // надо (Э39: при «e.x ≤ e.y» стояло 13% едущего фона, −3.7 дБ).
    let cam = e.x < params.tau;
    let still = e.x > 2.0 * params.tau && e.y < 0.5 * params.tau;
    textureStore(cls, id.xy, vec4u(select(select(0u, 2u, still), 1u, cam), 0u, 0u, 0u));
    if (cam) {
      atomicAdd(&count, 1u);
    }
  }
  workgroupBarrier();
  if (lid == 0u) {
    let c = atomicLoad(&count);
    if (c > 0u) {
      atomicAdd(&pan.cam, c);
    }
  }
}

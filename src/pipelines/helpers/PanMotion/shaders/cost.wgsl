// Цена сдвигов-кандидатов на уровне пирамиды, по плиткам: группа один раз
// берёт плитку A 32×32 и окрестность B во внутреннюю память и считает на ней
// все кандидаты — каждый пиксель читается из памяти один раз, а не на
// каждый кандидат (так было в 25–441 раз больше чтений: 12 мс на 1080p).
// Пишет по кандидату сумму min(|A(x) − B(x + off)|, cap) и число пикселей
// перекрытия; складывает sum.wgsl.

// Плитка 32 или 16 (верхний уровень: он маленький, и при 32 групп меньше,
// чем ядер у видеокарты). Плитка B — (TILE + 2·радиус)² ≤ 36²: радиус до 2
// при 32 и до 10 при 16. Вся память группы — 11 КБ (лимит WebGPU — 16).
override TILE: u32 = 32u;

@group(0) @binding(0) var prev: texture_2d<f32>;
@group(0) @binding(1) var cur: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> pan: Pan;
@group(0) @binding(3) var<uniform> params: Params;
@group(0) @binding(4) var<uniform> level: Level;
@group(0) @binding(5) var<storage, read_write> partials: array<vec2f>;

var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileB: array<f32, 1296>;
var<workgroup> slices: array<vec2f, 256>;

// Центр перебора: верхний уровень — с нуля, полный кадр — от сдвига с долей
// пикселя с половинного уровня, остальные — от лучшего ×2.
fn levelCenter() -> vec2i {
  if (level.top != 0u) {
    return vec2i(0);
  }
  if (level.level == 0u) {
    return vec2i(round(pan.dpx));
  }
  return pan.best * 2;
}

fn accumulate(k: u32, first: u32, step: u32, n: u32, center: vec2i, origin: vec2i, size: vec2i) -> vec2f {
  let r = level.radius;
  let shift = vec2u(k % n, k / n);
  let off = center + vec2i(shift) - vec2i(r);
  let spanB = TILE + 2u * u32(r);
  var acc = vec2f(0.0);
  // С шагом stride: сдвиг всей камеры по четверти пикселей виден так же.
  let side = TILE / level.stride;
  for (var i = first; i < side * side; i += step) {
    let local = vec2u(i % side, i / side) * level.stride;
    let index = local.y * TILE + local.x;
    let a = origin + vec2i(local);
    let b = a + off;
    if (all(a < size) && all(b >= vec2i(0)) && all(b < size)) {
      let pb = local + shift;
      acc += vec2f(min(abs(tileA[index] - tileB[pb.y * spanB + pb.x]), params.cap), 1.0);
    }
  }
  return acc;
}

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(num_workgroups) groups: vec3u,
  @builtin(local_invocation_index) lid: u32,
) {
  let r = level.radius;
  let n = u32(2 * r + 1);
  let count = n * n;
  let center = levelCenter();
  let size = vec2i(textureDimensions(prev));
  let origin = vec2i(wid.xy * TILE);
  let spanB = TILE + 2u * u32(r);
  let originB = origin + center - vec2i(r);

  for (var i = lid; i < TILE * TILE; i += 256u) {
    let p = origin + vec2i(i32(i % TILE), i32(i / TILE));
    tileA[i] = textureLoad(prev, clamp(p, vec2i(0), size - 1), 0).r;
  }
  for (var i = lid; i < spanB * spanB; i += 256u) {
    let p = originB + vec2i(i32(i % spanB), i32(i / spanB));
    tileB[i] = textureLoad(cur, clamp(p, vec2i(0), size - 1), 0).r;
  }
  workgroupBarrier();

  let group = (wid.y * groups.x + wid.x) * count;
  if (count > 256u) {
    // Кандидатов больше, чем потоков (верхний уровень): поток — на кандидата.
    for (var k = lid; k < count; k += 256u) {
      partials[group + k] = accumulate(k, 0u, 1u, n, center, origin, size);
    }
    return;
  }

  // Иначе на кандидата — несколько потоков, каждый на свою долю пикселей.
  let parts = 256u / count;
  let k = lid % count;
  let part = lid / count;
  var acc = vec2f(0.0);
  if (part < parts) {
    acc = accumulate(k, part, parts, n, center, origin, size);
  }
  slices[lid] = acc;
  workgroupBarrier();
  if (part == 0u) {
    var total = vec2f(0.0);
    for (var j = 0u; j < parts; j++) {
      total += slices[k + j * count];
    }
    partials[group + k] = total;
  }
}

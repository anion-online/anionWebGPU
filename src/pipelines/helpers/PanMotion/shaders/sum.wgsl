// Итог цены кандидата: сумма по плиткам cost.wgsl, среднее по перекрытию.
// Группа на кандидата. Перекрытие меньше четверти уровня — не в счёт.

@group(0) @binding(0) var<storage, read_write> pan: Pan;
@group(0) @binding(1) var<uniform> level: Level;
@group(0) @binding(2) var<storage, read_write> partials: array<vec2f>;

var<workgroup> part: array<vec2f, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
  let n = u32(2 * level.radius + 1);
  let count = n * n;
  let k = wid.x;
  var acc = vec2f(0.0);
  for (var g = lid; g < level.groups; g += 256u) {
    acc += partials[g * count + k];
  }
  part[lid] = acc;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) {
      part[lid] += part[lid + s];
    }
    workgroupBarrier();
  }
  if (lid == 0u) {
    let total = part[0];
    pan.costs[k] = select(1e9, total.x / max(total.y, 1.0), total.y * 4.0 >= f32(level.area));
  }
}

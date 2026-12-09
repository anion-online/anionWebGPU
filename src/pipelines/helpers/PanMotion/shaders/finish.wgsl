// Решение «ровная панорама»: сдвиг в пределах, слой «камера» занимает
// почти весь кадр, скорость та же, что на прошлом промежутке.

@group(0) @binding(0) var<storage, read_write> pan: Pan;
@group(0) @binding(1) var<uniform> params: Params;

@compute @workgroup_size(1)
fn main() {
  let share = f32(atomicLoad(&pan.cam)) / params.area;
  let len = length(pan.dpx);
  let v = pan.dpx / params.span;
  let steady = pan.primed != 0u && length(v - pan.v) * params.span <= params.steady;
  let ok = steady && share >= params.camMin && len >= params.dMin && len <= params.dMax;
  pan.gate = select(0u, 1u, ok);
  pan.v = v;
  pan.primed = 1u;
}

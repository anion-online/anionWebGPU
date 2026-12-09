// Лучший кандидат уровня; на двух нижних (1/2 и полный кадр) — ещё доля
// пикселя параболой и сдвиг в px источника и долях кадра: с 1/2 — центр
// для полного кадра, с полного — итог.

@group(0) @binding(0) var<storage, read_write> pan: Pan;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<uniform> level: Level;

fn parabola(m: f32, c: f32, p: f32) -> f32 {
  let den = m - 2.0 * c + p;
  if (den <= 1e-9) {
    return 0.0;
  }
  return clamp(0.5 * (m - p) / den, -0.5, 0.5);
}

fn total(k: i32) -> f32 {
  return pan.costs[k];
}

@compute @workgroup_size(1)
fn main() {
  let n = 2 * level.radius + 1;
  var bestK = 0;
  var bestC = 1e30;
  for (var k = 0; k < n * n; k++) {
    let c = total(k);
    if (c < bestC) {
      bestC = c;
      bestK = k;
    }
  }
  var center = pan.best * 2;
  if (level.top != 0u) {
    center = vec2i(0);
  } else if (level.level == 0u) {
    center = vec2i(round(pan.dpx));
  }
  let i = bestK % n;
  let j = bestK / n;
  let best = center + vec2i(i - level.radius, j - level.radius);
  pan.best = best;

  if (level.level <= 1u) {
    var sub = vec2f(0.0);
    if (i > 0 && i < n - 1) {
      sub.x = parabola(total(bestK - 1), bestC, total(bestK + 1));
    }
    if (j > 0 && j < n - 1) {
      sub.y = parabola(total(bestK - n), bestC, total(bestK + n));
    }
    pan.dpx = (vec2f(best) + sub) * select(1.0, 2.0, level.level == 1u);
    pan.d = pan.dpx / params.size;
  }
}

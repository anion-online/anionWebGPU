import { FrameGate, Launch, launcher } from '../helpers/FrameGate';

/**
 * Пересчёт по плиткам (Э37). Плитка — область рабочей группы слоя половинной
 * сетки: 32×8 сетки = 64×16 пикселей входа сети. Кадр сравнивается с опорным
 * по плиткам; слои считают только плитки, выход которых мог измениться, и
 * запас вокруг них, нужный следующим слоям. Остальной выход — прошлый.
 *
 * Запасы: выход плитки зависит от входа в радиусе `reach` пикселей (поле
 * зрения сети и цветности) — изменённые плитки расширяются на него, это O.
 * Слой k (из L) должен быть верен на O ⊕ (L − 1 − k) пикселей сетки: по этому
 * запасу у каждого слоя свой список плиток. Значения вне запаса в буферах
 * ping/pong — от другого слоя, но их никто не читает: слой k читает k−1 на
 * один пиксель дальше своего запаса, а запас k−1 на пиксель шире.
 */
export const TILE_GRID: [number, number] = [32, 8];

export interface TileMapDescriptor {
  device: GPUDevice;
  /** Вход сети (кадр после уменьшения и дебандинга). */
  inputTexture: GPUTexture;
  /** Размер сетки слоёв (половина кадра с округлением вверх). */
  gridW: number;
  gridH: number;
  /** Число слоёв 3×3 сети. */
  layers: number;
  /** Поле зрения выхода в пикселях входа (сеть и цветность). */
  reach: number;
  /** Порог max |Δ| плитки в уровнях 8 бит, 0 — только точные совпадения. */
  threshold: number;
  /** Порог среднего знакового сдвига плитки по каналу, уровни 8 бит. */
  meanThreshold?: number;
  /**
   * Порог |Δ| среднего по блоку 4×4, уровни 8 бит; 0 — нет. Медленный сдвиг
   * мягкого фона (панорама) даёт малый max |Δ| — плитка стоит, пока сдвиг не
   * накопится, и догоняет скачком, соседние — в другие кадры: фон дёргается
   * кусками. Среднее по блоку мелкий шум гасит, а сдвиг плавного рисунка —
   * нет. Шум x264 у Kodik крупный, блоками — там признак срабатывает почти
   * везде и выигрыш плиток пропадает (Э37).
   */
  blockThreshold?: number;
  gate?: FrameGate;
  name?: string;
}

/** Счётчики с момента сборки: кадры, где плитки считались, и сколько. */
export interface TileStats {
  /** Кадров, прошедших ворота (на них работали плитки). */
  frames: number;
  /** Плиток всего в кадре. */
  tiles: number;
  /** Слоёв сети: полный кадр — tiles × layers плиток по слоям. */
  layers: number;
  /** Сумма по кадрам и слоям посчитанных плиток. */
  layerTiles: number;
  /** Сумма по кадрам плиток выхода (O). */
  outputTiles: number;
}

const DIFF_WGSL = (tw: number, th: number) => `
// Плитки, шаг 1: max |Δ| и знаковый сдвиг плитки с опорным, уровни 8 бит.
struct Params { tilesX: u32, threshold: u32, meanLimit: f32, blockLimit: i32 }
@group(0) @binding(0) var cur: texture_2d<f32>;
@group(0) @binding(1) var prev: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> flags: array<u32>;
@group(0) @binding(3) var<storage, read> params: Params;
// 0 — принудительно (первый кадр, invalidate): все плитки.
@group(0) @binding(4) var<storage, read> state: array<u32, 4>;

var<workgroup> groupMax: atomic<u32>;
var<workgroup> groupSum: array<atomic<i32>, 3>;
// Знаковые суммы Δ по блокам 4×4: ${tw / 4}×${th / 4} блоков × 3 канала.
var<workgroup> blockSum: array<atomic<i32>, ${(tw / 4) * (th / 4) * 3}>;
var<workgroup> blockMax: atomic<i32>;

@compute @workgroup_size(64, 4)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let dim = textureDimensions(cur);
  let x = wg.x * ${tw}u + lid.x;
  for (var j = 0u; j < ${th / 4}u; j++) {
    let y = wg.y * ${th}u + lid.y + j * 4u;
    if (x < dim.x && y < dim.y) {
      let s = vec3i(round(textureLoad(cur, vec2u(x, y), 0).rgb * 255.0) - round(textureLoad(prev, vec2u(x, y), 0).rgb * 255.0));
      let d = abs(s);
      atomicMax(&groupMax, u32(max(d.r, max(d.g, d.b))));
      atomicAdd(&groupSum[0], s.r);
      atomicAdd(&groupSum[1], s.g);
      atomicAdd(&groupSum[2], s.b);
      if (params.blockLimit > 0) {
        let b = (j * ${tw / 4}u + lid.x / 4u) * 3u;
        atomicAdd(&blockSum[b], s.r);
        atomicAdd(&blockSum[b + 1u], s.g);
        atomicAdd(&blockSum[b + 2u], s.b);
      }
    }
  }
  workgroupBarrier();
  let li = lid.y * 64u + lid.x;
  if (li < ${(tw / 4) * (th / 4) * 3}u) {
    atomicMax(&blockMax, abs(atomicLoad(&blockSum[li])));
  }
  workgroupBarrier();
  if (lid.x == 0u && lid.y == 0u) {
    let w = min(${tw}u, dim.x - wg.x * ${tw}u);
    let h = min(${th}u, dim.y - wg.y * ${th}u);
    let sums = abs(vec3f(f32(atomicLoad(&groupSum[0])), f32(atomicLoad(&groupSum[1])), f32(atomicLoad(&groupSum[2]))));
    let shifted = max(sums.x, max(sums.y, sums.z)) > params.meanLimit * f32(w * h);
    let blocky = params.blockLimit > 0 && atomicLoad(&blockMax) > params.blockLimit;
    let changed = atomicLoad(&groupMax) > params.threshold || shifted || blocky || state[0] != 0u;
    flags[wg.y * params.tilesX + wg.x] = select(0u, 1u, changed);
  }
}
`;

/** Шаг 2: одна группа строит списки плиток по запасам и аргументы запуска. */
const LIST_WGSL = (rings: [number, number][], weights: number[], tilesX: number, tilesY: number) => {
  const maxX = Math.max(...rings.map(([x]) => x));
  const maxY = Math.max(...rings.map(([, y]) => y));
  const lists = rings.map((_, j) => `@group(0) @binding(${3 + j}) var<storage, read_write> list${j}: array<u32>;`).join('\n');
  const marks = rings.map(([rx, ry], j) => `          if (adx <= ${rx} && ady <= ${ry}) { hit[${j}] = true; }`).join('\n');
  const appends = rings.map((_, j) => `    if (hit[${j}]) { list${j}[atomicAdd(&counts[${j}], 1u)] = cell; }`).join('\n');
  const work = weights.map((w, j) => `${w}u * atomicLoad(&counts[${j}])`).join(' + ');
  return `
const TX: i32 = ${tilesX};
const TY: i32 = ${tilesY};
const RINGS: u32 = ${rings.length}u;
@group(0) @binding(0) var<storage, read> flags: array<u32>;
@group(0) @binding(1) var<storage, read_write> args: array<u32>;
// 0 — принудительно, 1 — кадров, 2 — плиток по слоям, 3 — плиток выхода.
@group(0) @binding(2) var<storage, read_write> state: array<u32, 4>;
${lists}

var<workgroup> counts: array<atomic<u32>, ${rings.length}>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  for (var i = i32(li); i < TX * TY; i += 256) {
    let x = i % TX;
    let y = i / TX;
    var hit: array<bool, ${rings.length}>;
    for (var dy = -${maxY}; dy <= ${maxY}; dy++) {
      let yy = y + dy;
      if (yy < 0 || yy >= TY) { continue; }
      for (var dx = -${maxX}; dx <= ${maxX}; dx++) {
        let xx = x + dx;
        if (xx < 0 || xx >= TX) { continue; }
        if (flags[yy * TX + xx] != 0u) {
          let adx = abs(dx);
          let ady = abs(dy);
${marks}
        }
      }
    }
    let cell = (u32(y) << 16u) | u32(x);
${appends}
  }
  workgroupBarrier();
  if (li == 0u) {
    for (var j = 0u; j < RINGS; j++) {
      args[j * 3u] = atomicLoad(&counts[j]);
      args[j * 3u + 1u] = 1u;
      args[j * 3u + 2u] = 1u;
    }
    state[0] = 0u;
    state[1] += 1u;
    state[2] += ${work};
    state[3] += atomicLoad(&counts[0]);
  }
}
`;
};

/** Шаг 3: плитки выхода (O) — их вход становится опорным. */
const COPY_WGSL = (tw: number, th: number) => `
@group(0) @binding(0) var cur: texture_2d<f32>;
@group(0) @binding(1) var prev: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<storage, read> list: array<u32>;

@compute @workgroup_size(64, 4)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let cell = list[wg.x];
  let dim = textureDimensions(cur);
  let x = (cell & 0xffffu) * ${tw}u + lid.x;
  for (var j = 0u; j < ${th / 4}u; j++) {
    let y = (cell >> 16u) * ${th}u + lid.y + j * 4u;
    if (x < dim.x && y < dim.y) {
      textureStore(prev, vec2u(x, y), textureLoad(cur, vec2u(x, y), 0));
    }
  }
}
`;

export class TileMap {
  readonly name: string;

  readonly ready: Promise<void>;

  readonly tilesX: number;

  readonly tilesY: number;

  private device: GPUDevice;

  private args: GPUBuffer;

  private params: GPUBuffer;

  private state: GPUBuffer;

  private lists: GPUBuffer[];

  /** Запас каждого слоя — номер списка. */
  private layerRing: number[];

  private layers: number;

  private diffLaunch: Launch;

  private listLaunch: Launch;

  private passes: { pipeline?: GPUComputePipeline; bindGroup?: GPUBindGroup; dispatch: (pass: GPUComputePassEncoder) => void }[] = [];

  private reading?: Promise<TileStats>;

  private readback?: GPUBuffer;

  constructor({
    device, inputTexture, gridW, gridH, layers, reach, threshold, meanThreshold = 0.5, blockThreshold = 0, gate, name = 'tiles',
  }: TileMapDescriptor) {
    this.name = name;
    this.device = device;
    this.layers = layers;
    const [gx, gy] = TILE_GRID;
    // Пиксели входа на плитку: сетка вдвое реже кадра.
    const tw = 2 * gx;
    const th = 2 * gy;
    this.tilesX = Math.ceil(gridW / gx);
    this.tilesY = Math.ceil(gridH / gy);
    const count = this.tilesX * this.tilesY;
    if (this.tilesX > 0xffff || this.tilesY > 0xffff) throw new Error(`${name}: кадр слишком велик`);

    // Запас O в плитках, затем у слоя k ещё ⌈h/32⌉ × ⌈h/8⌉, h = L − 1 − k.
    const ox = Math.ceil(reach / tw);
    const oy = Math.ceil(reach / th);
    const ringOf = (h: number): [number, number] => [ox + Math.ceil(h / gx), oy + Math.ceil(h / gy)];
    const rings: [number, number][] = [[ox, oy]];
    this.layerRing = Array.from({ length: layers }, (_, k) => {
      const [rx, ry] = ringOf(layers - 1 - k);
      let j = rings.findIndex(([x, y]) => x === rx && y === ry);
      if (j < 0) j = rings.push([rx, ry]) - 1;
      return j;
    });
    const weights = rings.map((_, j) => this.layerRing.filter((r) => r === j).length);

    const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    this.args = device.createBuffer({
      label: `${name}: args`, size: rings.length * 12, usage: GPUBufferUsage.INDIRECT | storage,
    });
    this.lists = rings.map((_, j) => device.createBuffer({ label: `${name}: list ${j}`, size: count * 4, usage: storage }));
    const flags = device.createBuffer({ label: `${name}: flags`, size: count * 4, usage: storage });
    this.state = device.createBuffer({
      label: `${name}: state`, size: 16, usage: storage | GPUBufferUsage.COPY_SRC,
    });
    this.params = device.createBuffer({ label: `${name}: params`, size: 16, usage: storage });
    const p = new ArrayBuffer(16);
    new Uint32Array(p, 0, 2).set([this.tilesX, Math.max(0, Math.floor(threshold))]);
    new Float32Array(p, 8, 1).set([Math.max(0, meanThreshold)]);
    // Сумма по 16 пикселям блока; 0 — проверка выключена.
    new Int32Array(p, 12, 1).set([blockThreshold > 0 ? Math.max(1, Math.round(blockThreshold * 16)) : 0]);
    device.queue.writeBuffer(this.params, 0, p, 0, 16);
    this.invalidate();

    const prev = device.createTexture({
      label: `${name}: previous`,
      size: [inputTexture.width, inputTexture.height, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
    });

    this.diffLaunch = launcher(gate, this.tilesX, this.tilesY);
    this.listLaunch = launcher(gate, 1, 1);
    const compile = (label: string, code: string, entries: (pipeline: GPUComputePipeline) => GPUBindGroupEntry[],
      dispatch: (pass: GPUComputePassEncoder) => void) => {
      const step: TileMap['passes'][number] = { dispatch };
      this.passes.push(step);
      return device.createComputePipelineAsync({
        label: `${name}: ${label}`,
        layout: 'auto',
        compute: { module: device.createShaderModule({ label: `${name}: ${label}`, code }), entryPoint: 'main' },
      }).then((pipeline) => {
        step.pipeline = pipeline;
        step.bindGroup = device.createBindGroup({
          label: `${name}: ${label}`, layout: pipeline.getBindGroupLayout(0), entries: entries(pipeline),
        });
      });
    };
    this.ready = Promise.all([
      compile('diff', DIFF_WGSL(tw, th), () => [
        { binding: 0, resource: inputTexture.createView() },
        { binding: 1, resource: prev.createView() },
        { binding: 2, resource: { buffer: flags } },
        { binding: 3, resource: { buffer: this.params } },
        { binding: 4, resource: { buffer: this.state } },
      ], (pass) => this.diffLaunch.dispatch(pass)),
      compile('list', LIST_WGSL(rings, weights, this.tilesX, this.tilesY), () => [
        { binding: 0, resource: { buffer: flags } },
        { binding: 1, resource: { buffer: this.args } },
        { binding: 2, resource: { buffer: this.state } },
        ...this.lists.map((buffer, j) => ({ binding: 3 + j, resource: { buffer } })),
      ], (pass) => this.listLaunch.dispatch(pass)),
      compile('copy', COPY_WGSL(tw, th), () => [
        { binding: 0, resource: inputTexture.createView() },
        { binding: 1, resource: prev.createView() },
        { binding: 2, resource: { buffer: this.lists[0] } },
      ], (pass) => pass.dispatchWorkgroupsIndirect(this.args, 0)),
    ]).then(() => undefined);
  }

  /** Посчитать в следующем кадре все плитки. */
  invalidate(): void {
    this.device.queue.writeBuffer(this.state, 0, new Uint32Array([1]));
  }

  /** До compute-прохода: на повторе (ворота) аргументы слоёв остаются нулями. */
  reset(encoder: GPUCommandEncoder): void {
    encoder.clearBuffer(this.args);
  }

  /** Разница, списки и опорный кадр — в начале compute-прохода сети. */
  encode(pass: GPUComputePassEncoder): void {
    for (const step of this.passes) {
      if (!step.pipeline || !step.bindGroup) throw new Error(`${this.name}: шейдеры ещё компилируются — дождитесь ready.`);
      pass.setPipeline(step.pipeline);
      pass.setBindGroup(0, step.bindGroup);
      step.dispatch(pass);
    }
  }

  /** Запуск слоя `k` и его список плиток (привязка `cells` шейдера). */
  layer(k: number): { launch: Launch; cells: GPUBuffer } {
    const j = this.layerRing[k];
    return {
      launch: { dispatch: (pass) => pass.dispatchWorkgroupsIndirect(this.args, j * 12) },
      cells: this.lists[j],
    };
  }

  readStats(): Promise<TileStats> {
    if (this.reading) return this.reading;
    this.readback ??= this.device.createBuffer({
      label: `${this.name}: readback`, size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const readback = this.readback;
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(this.state, 0, readback, 0, 16);
    this.device.queue.submit([encoder.finish()]);
    const tiles = this.tilesX * this.tilesY;
    this.reading = readback.mapAsync(GPUMapMode.READ).then(() => {
      const s = new Uint32Array(readback.getMappedRange().slice(0));
      readback.unmap();
      return { frames: s[1], tiles, layers: this.layers, layerTiles: s[2], outputTiles: s[3] };
    }).finally(() => { this.reading = undefined; });
    return this.reading;
  }
}

import commonWGSL from './shaders/common.wgsl';
import pyramidWGSL from './shaders/pyramid.wgsl';
import costWGSL from './shaders/cost.wgsl';
import sumWGSL from './shaders/sum.wgsl';
import pickWGSL from './shaders/pick.wgsl';
import errWGSL from './shaders/err.wgsl';
import classifyWGSL from './shaders/classify.wgsl';
import finishWGSL from './shaders/finish.wgsl';

export interface PanMotionDescriptor {
  device: GPUDevice;
  /** Кадр видео (вход цепочки) с TEXTURE_BINDING; читается в encode. */
  source: GPUTexture;
  /** Усечение |Δ| в цене сдвига, доли 1. По умолчанию 24/255. */
  cap?: number;
  /** Порог слоя, средняя |Δ| яркости в окне, доли 1. По умолчанию 6/255. */
  tau?: number;
  /** Доля кадра, не противоречащая сдвигу камеры, для панорамы. По умолчанию 0.8. */
  camMin?: number;
  /** Сдвиг между кадрами, px источника. По умолчанию 0.5…32. */
  dMin?: number;
  dMax?: number;
  /** Насколько сдвиг может отличаться от прошлого промежутка, px. По умолчанию 0.5. */
  steady?: number;
  name?: string;
}

/** Байт в буфере состояния (см. Pan в common.wgsl): 48 + 121 цена. */
const STATE_SIZE = 48 + 121 * 4;
/** Смещения полей Pan. */
const GATE_OFFSET = 8;
const CAM_OFFSET = 40;
const view = (texture: GPUTexture): GPUTextureView => texture.createView();

/**
 * Перебор сверху вниз: уровень пирамиды, радиус, плитка cost.wgsl (плитка +
 * 2·радиус ≤ 36) и шаг по пикселям. Сверху ±5 на 1/16 — те же ±80 px кадра;
 * на полном кадре ±2 вокруг сдвига с долей пикселя с 1/2. На 1/4 и 1/2 —
 * каждый второй пиксель по x и y, на полном кадре — каждый четвёртый:
 * сдвиг всей камеры виден так же, а перебор упирался в число сравнений
 * (Э39: 15 мс на 1080p при сравнении всех пикселей).
 */
const LEVELS = [
  { level: 4, radius: 5, tile: 16, stride: 1 },
  { level: 3, radius: 2, tile: 32, stride: 1 },
  { level: 2, radius: 2, tile: 32, stride: 2 },
  { level: 1, radius: 2, tile: 32, stride: 2 },
  { level: 0, radius: 2, tile: 32, stride: 4 },
];
/** Уровней пирамиды: 0 — полный кадр … 4 — 1/16. */
const PYRAMID = 5;
/** Уровень пирамиды карты слоёв: 1/4 кадра. */
const CLASS_LEVEL = 2;

/**
 * Сдвиг камеры между соседними кадрами видео (Э39): пирамида яркости до 1/16,
 * полный перебор ±5 на 1/16 (±80 px), уточнение на 1/8, 1/4, 1/2 и целом кадре,
 * доля пикселя параболой; карта слоёв на 1/4 («камера», «стоит», «другое») и решение
 * «ровная панорама» — всё на GPU, без ожидания CPU. Растяжение на экран
 * берёт `stateBuffer` (d, gate) и `classTexture` и между кадрами видео
 * сдвигает кадр дальше на t·d: картинка панорамы едет плавно с частотой
 * экрана, а сеть считает только настоящие кадры.
 *
 * Первый кадр и `invalidate()` — только пирамида, панорамы нет.
 */
export class PanMotion {
  readonly ready: Promise<void>;

  /** Состояние Pan (common.wgsl): d — доли кадра, gate — 1 у панорамы. */
  readonly stateBuffer: GPUBuffer;

  /** Карта слоёв r32uint на 1/4 кадра: 1 — камера, 2 — стоит, 0 — другое. */
  readonly classTexture: GPUTexture;

  /** Последнее прочитанное решение (на кадр-другой позже GPU). */
  gate = false;

  private device: GPUDevice;

  private size: [number, number];

  private paramsBuffer: GPUBuffer;

  private params: Float32Array;

  private levelBuffers: GPUBuffer[];

  /** Плиток cost.wgsl по уровням (x, y). */
  private tiles: [number, number][];

  /** Суммы плиток по кандидатам (cost.wgsl → sum.wgsl). */
  private partials: GPUBuffer;

  /** Пирамиды [кадр][уровень 0..4]: прошлая и текущая меняются местами. */
  private pyramids: GPUTexture[][];

  private errTexture: GPUTexture;

  private readback: GPUBuffer;

  private reading = false;

  private copied = false;

  private primed = false;

  /** Какая из пирамид — текущая. */
  private current = 0;

  private pipelines?: {
    first: GPUComputePipeline;
    next: GPUComputePipeline;
    cost: GPUComputePipeline;
    cost16: GPUComputePipeline;
    sum: GPUComputePipeline;
    pick: GPUComputePipeline;
    err: GPUComputePipeline;
    classify: GPUComputePipeline;
    finish: GPUComputePipeline;
  };

  private groups?: {
    /** [текущая пирамида][уровень] */
    pyramid: GPUBindGroup[][];
    cost: GPUBindGroup[][];
    sum: GPUBindGroup[];
    pick: GPUBindGroup[];
    err: GPUBindGroup[];
    classify: GPUBindGroup;
    finish: GPUBindGroup;
  };

  constructor({
    device,
    source,
    cap = 24 / 255,
    tau = 6 / 255,
    camMin = 0.8,
    dMin = 0.5,
    dMax = 32,
    steady = 0.5,
    name = 'pan motion',
  }: PanMotionDescriptor) {
    if (!(source.usage & GPUTextureUsage.TEXTURE_BINDING)) {
      throw new Error(`${name}: нужен кадр с TEXTURE_BINDING`);
    }
    this.device = device;
    this.size = [source.width, source.height];
    const levelSize = (level: number): [number, number] => [Math.max(1, source.width >> level), Math.max(1, source.height >> level)];
    const map = levelSize(CLASS_LEVEL);

    this.stateBuffer = device.createBuffer({
      label: `${name} state`,
      size: Math.ceil(STATE_SIZE / 16) * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    this.params = new Float32Array([1 / 24, cap, tau, camMin, dMin, dMax, steady, map[0] * map[1], source.width, source.height, 0, 0]);
    this.paramsBuffer = device.createBuffer({
      label: `${name} params`,
      size: this.params.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.paramsBuffer, 0, this.params);
    this.tiles = LEVELS.map(({ level, tile }) => levelSize(level).map((n) => Math.ceil(n / tile)) as [number, number]);
    this.levelBuffers = LEVELS.map(({ level, radius, stride }, i) => {
      const buffer = device.createBuffer({
        label: `${name} level ${level}`,
        size: 32,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      const [w, h] = levelSize(level).map((n) => Math.ceil(n / stride));
      const top = i === 0 ? 1 : 0;
      device.queue.writeBuffer(buffer, 0, new Int32Array([radius, level, this.tiles[i][0] * this.tiles[i][1], w * h, stride, top, 0, 0]));
      return buffer;
    });
    const partials = Math.max(...LEVELS.map(({ radius }, i) => (2 * radius + 1) ** 2 * this.tiles[i][0] * this.tiles[i][1]));
    this.partials = device.createBuffer({ label: `${name} partials`, size: partials * 8, usage: GPUBufferUsage.STORAGE });

    const level = (w: number, h: number, i: number): GPUTexture => device.createTexture({
      label: `${name} pyramid ${i}`,
      size: [Math.max(1, w), Math.max(1, h)],
      format: 'r32float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.pyramids = [0, 1].map(() => Array.from({ length: PYRAMID }, (_, i) => level(source.width >> i, source.height >> i, i)));
    this.errTexture = device.createTexture({
      label: `${name} errors`,
      size: map,
      format: 'rg32float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.classTexture = device.createTexture({
      label: `${name} classes`,
      size: map,
      format: 'r32uint',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.readback = device.createBuffer({
      label: `${name} readback`,
      size: 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    const compile = (code: string, label: string, constants?: Record<string, number>): Promise<GPUComputePipeline> =>
      device.createComputePipelineAsync({
        label: `${name} ${label}`,
        layout: 'auto',
        compute: {
          module: device.createShaderModule({ label: `${name} ${label}`, code: `${commonWGSL}\n${code}` }),
          entryPoint: 'main',
          constants,
        },
      });

    this.ready = Promise.all([
      compile(pyramidWGSL, 'pyramid rgb', { FROM_RGB: 1 }),
      compile(pyramidWGSL, 'pyramid'),
      compile(costWGSL, 'cost'),
      compile(costWGSL, 'cost 16', { TILE: 16 }),
      compile(sumWGSL, 'sum'),
      compile(pickWGSL, 'pick'),
      compile(errWGSL, 'errors'),
      compile(classifyWGSL, 'classify'),
      compile(finishWGSL, 'finish'),
    ]).then(([first, next, cost, cost16, sum, pick, err, classify, finish]) => {
      this.pipelines = { first, next, cost, cost16, sum, pick, err, classify, finish };
      this.groups = this.bindGroups(source);
    });
  }

  /** Следующий кадр — без панорамы (перемотка, смена источника). */
  invalidate(): void {
    this.primed = false;
  }

  /**
   * Сдвиг от прошлого кадра к текущему; кадр уже должен лежать в `source`
   * (после FrameImport или копии, в том же энкодере). `span` — секунд
   * видео между ними. Пока проходы компилируются — ничего, панорамы нет.
   */
  encode(encoder: GPUCommandEncoder, span: number): void {
    const { pipelines, groups } = this;
    if (!pipelines || !groups) {
      return;
    }
    this.current = 1 - this.current;
    const cur = this.current;
    const pyramid = this.pyramids[cur];

    const pass = encoder.beginComputePass({ label: 'pan motion' });
    pyramid.forEach((texture, i) => {
      pass.setPipeline(i === 0 ? pipelines.first : pipelines.next);
      pass.setBindGroup(0, groups.pyramid[cur][i]);
      pass.dispatchWorkgroups(Math.ceil(texture.width / 8), Math.ceil(texture.height / 8));
    });
    pass.end();

    if (!this.primed) {
      this.primed = true;
      // gate и primed — в ноль: прошлой скорости нет.
      encoder.clearBuffer(this.stateBuffer, GATE_OFFSET, 8);
      this.copyGate(encoder);
      return;
    }

    this.params[0] = span > 0 && span < 1 ? span : 1 / 24;
    this.device.queue.writeBuffer(this.paramsBuffer, 0, this.params, 0, 1);
    encoder.clearBuffer(this.stateBuffer, CAM_OFFSET, 4);

    const search = encoder.beginComputePass({ label: 'pan search' });
    LEVELS.forEach(({ radius, tile }, i) => {
      search.setPipeline(tile === 16 ? pipelines.cost16 : pipelines.cost);
      search.setBindGroup(0, groups.cost[cur][i]);
      search.dispatchWorkgroups(...this.tiles[i]);
      search.setPipeline(pipelines.sum);
      search.setBindGroup(0, groups.sum[i]);
      search.dispatchWorkgroups((2 * radius + 1) ** 2);
      search.setPipeline(pipelines.pick);
      search.setBindGroup(0, groups.pick[i]);
      search.dispatchWorkgroups(1);
    });
    const [w, h] = [this.classTexture.width, this.classTexture.height];
    search.setPipeline(pipelines.err);
    search.setBindGroup(0, groups.err[cur]);
    search.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
    search.setPipeline(pipelines.classify);
    search.setBindGroup(0, groups.classify);
    search.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
    search.setPipeline(pipelines.finish);
    search.setBindGroup(0, groups.finish);
    search.dispatchWorkgroups(1);
    search.end();
    this.copyGate(encoder);
  }

  /** После `queue.submit` с encode: читает решение для `gate` (без ожидания). */
  read(): void {
    if (!this.copied || this.reading) {
      return;
    }
    this.copied = false;
    this.reading = true;
    this.readback.mapAsync(GPUMapMode.READ).then(
      () => {
        this.gate = new Uint32Array(this.readback.getMappedRange())[0] !== 0;
        this.readback.unmap();
        this.reading = false;
      },
      // Буфер уничтожили вместе с цепочкой.
      () => { this.reading = false; },
    );
  }

  destroy(): void {
    for (const texture of [...this.pyramids.flat(), this.errTexture, this.classTexture]) {
      texture.destroy();
    }
    for (const buffer of [this.stateBuffer, this.paramsBuffer, this.readback, this.partials, ...this.levelBuffers]) {
      buffer.destroy();
    }
  }

  private copyGate(encoder: GPUCommandEncoder): void {
    if (!this.reading) {
      encoder.copyBufferToBuffer(this.stateBuffer, GATE_OFFSET, this.readback, 0, 4);
      this.copied = true;
    }
  }

  private bindGroups(source: GPUTexture): NonNullable<PanMotion['groups']> {
    const { device } = this;
    const pipelines = this.pipelines!;
    const group = (pipeline: GPUComputePipeline, resources: GPUBindingResource[]): GPUBindGroup =>
      device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: resources.map((resource, binding) => ({ binding, resource })),
      });
    const state = { buffer: this.stateBuffer };
    const params = { buffer: this.paramsBuffer };

    return {
      pyramid: [0, 1].map((cur) => this.pyramids[cur].map((dst, i) =>
        group(i === 0 ? pipelines.first : pipelines.next, [view(i === 0 ? source : this.pyramids[cur][i - 1]), view(dst)]))),
      cost: [0, 1].map((cur) => LEVELS.map(({ level, tile }, i) => group(tile === 16 ? pipelines.cost16 : pipelines.cost, [
        view(this.pyramids[1 - cur][level]),
        view(this.pyramids[cur][level]),
        state,
        params,
        { buffer: this.levelBuffers[i] },
        { buffer: this.partials },
      ]))),
      sum: LEVELS.map((_, i) => group(pipelines.sum, [state, { buffer: this.levelBuffers[i] }, { buffer: this.partials }])),
      pick: LEVELS.map((_, i) => group(pipelines.pick, [state, params, { buffer: this.levelBuffers[i] }])),
      err: [0, 1].map((cur) => group(pipelines.err, [
        view(this.pyramids[1 - cur][CLASS_LEVEL]),
        view(this.pyramids[cur][CLASS_LEVEL]),
        state,
        view(this.errTexture),
      ])),
      classify: group(pipelines.classify, [view(this.errTexture), view(this.classTexture), state, params]),
      finish: group(pipelines.finish, [state, params]),
    };
  }
}

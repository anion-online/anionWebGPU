/// <reference types="@webgpu/types" />
//#region src/pipelines/helpers/PanMotion/index.d.ts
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
export declare class PanMotion {
  readonly ready: Promise<void>;
  /** Состояние Pan (common.wgsl): d — доли кадра, gate — 1 у панорамы. */
  readonly stateBuffer: GPUBuffer;
  /** Карта слоёв r32uint на 1/4 кадра: 1 — камера, 2 — стоит, 0 — другое. */
  readonly classTexture: GPUTexture;
  /** Последнее прочитанное решение (на кадр-другой позже GPU). */
  gate: boolean;
  private device;
  private size;
  private paramsBuffer;
  private params;
  private levelBuffers;
  /** Плиток cost.wgsl по уровням (x, y). */
  private tiles;
  /** Суммы плиток по кандидатам (cost.wgsl → sum.wgsl). */
  private partials;
  /** Пирамиды [кадр][уровень 0..4]: прошлая и текущая меняются местами. */
  private pyramids;
  private errTexture;
  private readback;
  private reading;
  private copied;
  private primed;
  /** Какая из пирамид — текущая. */
  private current;
  private pipelines?;
  private groups?;
  constructor({ device, source, cap, tau, camMin, dMin, dMax, steady, name }: PanMotionDescriptor);
  /** Следующий кадр — без панорамы (перемотка, смена источника). */
  invalidate(): void;
  /**
   * Сдвиг от прошлого кадра к текущему; кадр уже должен лежать в `source`
   * (после FrameImport или копии, в том же энкодере). `span` — секунд
   * видео между ними. Пока проходы компилируются — ничего, панорамы нет.
   */
  encode(encoder: GPUCommandEncoder, span: number): void;
  /** После `queue.submit` с encode: читает решение для `gate` (без ожидания). */
  read(): void;
  destroy(): void;
  private copyGate;
  private bindGroups;
}
//#endregion
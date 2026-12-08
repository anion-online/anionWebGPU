/// <reference types="@webgpu/types" />
import { FrameGate } from "../../helpers/FrameGate/index.js";
import { Anime4KPipeline, Anime4KPresetPipelineDescriptor } from "../../interfaces.js";
import { Deband, DebandParams } from "../../denoise/Deband/index.js";
import { TileMap } from "../../compact/tiles.js";
import { CompactKernel } from "../../compact/shaders.js";
import { CompactModelData } from "../../compact/index.js";
//#region src/pipelines/presets/ModeCompact/index.d.ts
export interface ModeCompactPresetPipelineDescriptor extends Anime4KPresetPipelineDescriptor {
  /** Веса и описание из конвертера anion-dl; в пакет не входят (лицензия NC). */
  model: CompactModelData;
  /** Ядро, по умолчанию `fast`. */
  kernel?: CompactKernel;
  /**
   * Не пересчитывать повторяющиеся кадры (FrameGate): на повторе сеть не
   * запускается, выход остаётся прошлым. По умолчанию выключено.
   */
  skipUnchanged?: boolean;
  /** Порог повтора в уровнях 8 бит, по умолчанию 0 — только точные повторы. */
  unchangedThreshold?: number;
  /**
   * Цветность выхода: σ сглаживания цветности кадра, по умолчанию 2 — от
   * сети берётся только яркость (цветовые блоки сжатия сеть рисует пятнами).
   * 0 — цветность сети, как до Э12. См. CompactPipelineDescriptor.
   */
  chromaSigma?: number;
  /**
   * Порог сглаживания цветности (Э27): по умолчанию 0 — как в 1.x. 0.02 —
   * цветные линии не расплываются. См. CompactPipelineDescriptor.
   */
  chromaThreshold?: number;
  /**
   * Дебандинг до сети (Э21): `true` — с параметрами по умолчанию, объект —
   * со своими. По умолчанию выключен: выход тот же, что в 1.x.
   */
  deband?: boolean | DebandParams;
  /**
   * Restore CNNM из «С очисткой» (Э23) — снятие размытия, текст и линии
   * плотнее: `before` — на входе сети, `after` — в разрешении цели, как в
   * ModeCA. По умолчанию нет.
   */
  restore?: 'before' | 'after';
  /**
   * Запускать сеть при любой цели, в том числе не больше исходника (видео
   * 1080p в окне): ×2, затем уменьшение до цели. По умолчанию выключено — при
   * цели ≤ 1.2× исходника пресет отдаёт исходный кадр (Э32).
   */
  always?: boolean;
  /**
   * Размер входа сети (Э33): меньше исходника — кадр сначала уменьшается до
   * него (Catmull-Rom). Когда цель меньше исходника (1080p в окне), сеть на
   * полном кадре считает пиксели, которых не видно. Не больше исходника.
   */
  inputDimensions?: {
    width: number;
    height: number;
  };
  /** Цветность по контурам яркости (Э33). См. CompactPipelineDescriptor. */
  chromaGuide?: number;
  /**
   * Пересчёт по плиткам (Э37): сеть считает только плитки, где кадр
   * изменился больше `unchangedThreshold`, остальной выход — прошлый. Только
   * сети половинной сетки (U48/U32/U16). По умолчанию выключено. Объект —
   * свои пороги плитки (уровни 8 бит, см. CompactSR): `threshold` вместо
   * `unchangedThreshold`, `meanThreshold` — среднего сдвига,
   * `blockThreshold` — среднего по блоку 4×4 (медленные панорамы, Э37).
   */
  tiles?: boolean | {
    threshold?: number;
    meanThreshold?: number;
    blockThreshold?: number;
  };
}
/**
 * «Детали»: SRVGGNetCompact ×2 (AnimeJaNai V2 SuperUltraCompact), затем
 * уменьшение до цели, если она меньше 2× (Catmull-Rom). При цели ≤ 1.2×
 * исходника не делает ничего — как ModeArtCNN; с `always` — работает всегда.
 */
export declare class ModeCompact implements Anime4KPipeline {
  pipelines: Anime4KPipeline[];
  outputTexture: GPUTexture;
  ready: Promise<void>;
  /** Ворота повторов (skipUnchanged): счётчики — gate.readStats(). */
  gate?: FrameGate;
  /** Дебандинг (deband): параметры меняются на ходу — deband.set(). */
  deband?: Deband;
  /** Плитки (tiles): счётчики — tiles.readStats(). */
  tiles?: TileMap;
  private network?;
  constructor({ device, inputTexture, nativeDimensions, targetDimensions, model, kernel, skipUnchanged, unchangedThreshold, chromaSigma, chromaThreshold, deband, restore, always, inputDimensions, chromaGuide, tiles }: ModeCompactPresetPipelineDescriptor);
  updateParam(param: string, value: any): void;
  /**
   * Посчитать следующий кадр заново целиком — после смены параметров на ходу
   * (deband.set()): иначе плитки и ворота пересчитают только то, что
   * изменилось больше порога.
   */
  invalidate(): void;
  pass(encoder: GPUCommandEncoder): void;
  getOutputTexture(): GPUTexture;
}
//#endregion
/// <reference types="@webgpu/types" />
import { FrameGate, Launch } from "../helpers/FrameGate/index.js";
//#region src/pipelines/compact/tiles.d.ts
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
export declare class TileMap {
  readonly name: string;
  readonly ready: Promise<void>;
  readonly tilesX: number;
  readonly tilesY: number;
  private device;
  private args;
  private params;
  private state;
  private lists;
  /** Запас каждого слоя — номер списка. */
  private layerRing;
  private layers;
  private diffLaunch;
  private listLaunch;
  private passes;
  private reading?;
  private readback?;
  constructor({ device, inputTexture, gridW, gridH, layers, reach, threshold, meanThreshold, blockThreshold, gate, name }: TileMapDescriptor);
  /** Посчитать в следующем кадре все плитки. */
  invalidate(): void;
  /** До compute-прохода: на повторе (ворота) аргументы слоёв остаются нулями. */
  reset(encoder: GPUCommandEncoder): void;
  /** Разница, списки и опорный кадр — в начале compute-прохода сети. */
  encode(pass: GPUComputePassEncoder): void;
  /** Запуск слоя `k` и его список плиток (привязка `cells` шейдера). */
  layer(k: number): {
    launch: Launch;
    cells: GPUBuffer;
  };
  readStats(): Promise<TileStats>;
}
//#endregion
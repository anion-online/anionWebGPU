/// <reference types="@webgpu/types" />
//#region src/pipelines/helpers/FrameImport/index.d.ts
export interface FrameImportDescriptor {
  device: GPUDevice;
  /** Вход цепочки: rgba8unorm с STORAGE_BINDING, размер кадра. */
  texture: GPUTexture;
  name?: string;
}
/**
 * Кадр видео во вход цепочки без copyExternalImageToTexture (Э37): кадр
 * берётся как texture_external и пишется своим проходом в тот же энкодер,
 * что и цепочка. Результат бит в бит как у копии, а дешевле: Apple M5,
 * Chromium, медианы — 720p 0.7 → 0.5 мс, 1080p 1.2 → 0.8 мс (p95 1.9 → 1.2).
 * Пока проход компилируется — обычная копия.
 */
export declare class FrameImport {
  readonly ready: Promise<void>;
  private device;
  private texture;
  private view;
  private pipeline?;
  constructor({ device, texture, name }: FrameImportDescriptor);
  /** Кадр `source` — во вход; до звеньев цепочки в том же энкодере. */
  encode(encoder: GPUCommandEncoder, source: HTMLVideoElement | VideoFrame): void;
}
//#endregion
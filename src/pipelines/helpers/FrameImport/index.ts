const IMPORT_WGSL = `
@group(0) @binding(0) var frame: texture_external;
@group(0) @binding(1) var dst: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= textureDimensions(dst))) { return; }
  textureStore(dst, id.xy, textureLoad(frame, id.xy));
}
`;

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
export class FrameImport {
  readonly ready: Promise<void>;

  private device: GPUDevice;

  private texture: GPUTexture;

  private view: GPUTextureView;

  private pipeline?: GPUComputePipeline;

  constructor({ device, texture, name = 'frame import' }: FrameImportDescriptor) {
    if (texture.format !== 'rgba8unorm' || !(texture.usage & GPUTextureUsage.STORAGE_BINDING)) {
      throw new Error(`${name}: нужна текстура rgba8unorm с STORAGE_BINDING`);
    }
    this.device = device;
    this.texture = texture;
    this.view = texture.createView();
    this.ready = device.createComputePipelineAsync({
      label: name,
      layout: 'auto',
      compute: { module: device.createShaderModule({ label: name, code: IMPORT_WGSL }), entryPoint: 'main' },
    }).then((pipeline) => { this.pipeline = pipeline; });
  }

  /** Кадр `source` — во вход; до звеньев цепочки в том же энкодере. */
  encode(encoder: GPUCommandEncoder, source: HTMLVideoElement | VideoFrame): void {
    const { width, height } = this.texture;
    if (!this.pipeline) {
      this.device.queue.copyExternalImageToTexture({ source }, { texture: this.texture }, [width, height]);
      return;
    }
    const pass = encoder.beginComputePass({ label: 'frame import' });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        // Внешняя текстура живёт до конца задачи — группа на каждый кадр.
        { binding: 0, resource: this.device.importExternalTexture({ source }) },
        { binding: 1, resource: this.view },
      ],
    }));
    pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8));
    pass.end();
  }
}

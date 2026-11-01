import CanvasTileLayer from "ol/layer/Tile";
import WebGLTileLayer from "ol/layer/WebGLTile";
import ImageTileSource, { type Options as ImageSourceOptions } from "ol/source/ImageTile";

import { recoverCategoryStyle } from "./categoryStyles";

type TileUrl = (coordinate: number[]) => string | undefined;
const EMPTY_TILE = "data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 width=%221%22 height=%221%22/%3E";

export class ViewerTileSource extends ImageTileSource {
  private pending = new Set<() => void>();
  private generation = 0;

  constructor(options: ImageSourceOptions & { tileUrlFunction?: TileUrl; key?: string }) {
    const { tileUrlFunction, key, ...sourceOptions } = options;
    super({
      ...sourceOptions,
      tileSize: sourceOptions.tileGrid?.getTileSize(0),
      url: (z, x, y) => tileUrlFunction?.([z, x, y]) ?? EMPTY_TILE
    });
    this.installLoader(tileUrlFunction ?? (() => undefined));
    if (key !== undefined) this.setKey(key);
  }

  setTileUrlFunction(url: TileUrl, key?: string): void {
    // Stable keys keep cached textures and interim tiles when unrelated UI state changes.
    if (key !== undefined && key === this.getKey()) return;
    for (const cancel of this.pending) cancel();
    this.pending.clear();
    this.installLoader(url);
    this.clear();
    this.setKey(key ?? `viewer-generation-${++this.generation}`);
  }

  private installLoader(url: TileUrl): void {
    this.setLoader((z, x, y, options) => new Promise<HTMLImageElement>((resolve, reject) => {
      const image = new Image();
      image.crossOrigin = options.crossOrigin ?? null;
      const cleanup = () => {
        window.clearTimeout(timer);
        this.pending.delete(cancel);
        options.signal.removeEventListener("abort", cancel);
        image.onload = null; image.onerror = null;
      };
      const cancel = () => {
        cleanup(); image.src = "";
        reject(new DOMException("Tile request cancelled", "AbortError"));
      };
      const timer = window.setTimeout(() => { cleanup(); image.src = ""; reject(new Error("Tile request timed out")); }, 30000);
      this.pending.add(cancel);
      options.signal.addEventListener("abort", cancel, { once: true });
      const source = url([z, x, y]) ?? EMPTY_TILE;
      let retried = false;
      image.onload = () => { cleanup(); resolve(image); };
      image.onerror = () => {
        // A styled tile fails once its server forgot the style, for example after a restart.
        if (!retried && source.includes("style=")) {
          retried = true;
          void recoverCategoryStyle(source).then((recovered) => {
            if (recovered && !options.signal.aborted) image.src = `${source}&retry=1`;
            else { cleanup(); reject(new Error("Tile could not be loaded")); }
          });
          return;
        }
        cleanup(); reject(new Error("Tile could not be loaded"));
      };
      if (options.signal.aborted) cancel();
      else image.src = source;
    }));
  }

  protected disposeInternal(): void {
    for (const cancel of this.pending) cancel();
    super.disposeInternal();
  }
}

export type ViewerTileLayer = CanvasTileLayer<ViewerTileSource> | WebGLTileLayer;
let webglAvailable: boolean | undefined;

function supportsWebGL(): boolean {
  if (webglAvailable !== undefined) return webglAvailable;
  const canvas = document.createElement("canvas");
  const gl = canvas.getContext("webgl");
  webglAvailable = Boolean(gl);
  gl?.getExtension("WEBGL_lose_context")?.loseContext();
  return webglAvailable;
}

export function createViewerTileLayer(options: {
  source: ViewerTileSource;
  visible?: boolean;
  opacity?: number;
  zIndex?: number;
  preload?: number;
}): ViewerTileLayer {
  // A common source keeps projection, tile addressing, and fallback behavior identical.
  return supportsWebGL()
    ? new WebGLTileLayer({ ...options, cacheSize: 128 })
    : new CanvasTileLayer({ ...options, cacheSize: 128 });
}

import CanvasTileLayer from "ol/layer/Tile";
import WebGLTileLayer from "ol/layer/WebGLTile";
import ImageTileSource, { type Options as ImageSourceOptions } from "ol/source/ImageTile";

type TileUrl = (coordinate: number[]) => string | undefined;
const EMPTY_TILE = "data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 width=%221%22 height=%221%22/%3E";

export class ViewerTileSource extends ImageTileSource {
  constructor(options: ImageSourceOptions & { tileUrlFunction?: TileUrl; key?: string }) {
    const { tileUrlFunction, key, ...sourceOptions } = options;
    super({
      ...sourceOptions,
      tileSize: sourceOptions.tileGrid?.getTileSize(0),
      url: (z, x, y) => tileUrlFunction?.([z, x, y]) ?? EMPTY_TILE
    });
    if (key !== undefined) this.setKey(key);
  }

  setTileUrlFunction(url: TileUrl, key?: string): void {
    // Stable keys keep cached textures and interim tiles when unrelated UI state changes.
    if (key !== undefined && key === this.getKey()) return;
    this.setUrl((z, x, y) => url([z, x, y]) ?? EMPTY_TILE);
    if (key !== undefined) this.setKey(key);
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

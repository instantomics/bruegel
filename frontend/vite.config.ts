import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { fileURLToPath, URL } from "node:url";

export default defineConfig({
  base: "/assets/",
  plugins: [react()],
  build: {
    outDir: fileURLToPath(new URL("../src/bruegel/web/assets", import.meta.url)),
    assetsDir: "",
    emptyOutDir: true,
    rollupOptions: {
      output: {
        entryFileNames: "bruegel-[hash].js",
        assetFileNames: "bruegel-[hash][extname]",
        chunkFileNames: "bruegel-[hash].js",
        manualChunks(id) {
          if (id.includes("/node_modules/ol/")) return "openlayers";
          if (id.includes("/node_modules/react/") || id.includes("/node_modules/react-dom/")) {
            return "react";
          }
        }
      }
    }
  }
});

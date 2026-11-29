import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { fileURLToPath, URL } from "node:url";

export default defineConfig({
  base: "/assets/",
  plugins: [react()],
  // a host mounts Bruegel under a prefix of its own and rewrites the page's links to the
  // assets; the stylesheet's (its fonts) are written beside it, so they follow by themselves
  experimental: {
    renderBuiltUrl(_filename, { hostType }) {
      return hostType === "css" ? { relative: true } : undefined;
    }
  },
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

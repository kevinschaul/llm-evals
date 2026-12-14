import { defineConfig } from "vite";

export default defineConfig({
  esbuild: {
    loader: "jsx",
    include: /src\/.*\.[jt]sx?$/,
    exclude: [],
    jsx: "automatic",
  },
});

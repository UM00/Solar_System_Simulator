// Astro settings for the project website (published on GitHub Pages).
import { defineConfig } from 'astro/config';
import { fileURLToPath } from 'node:url';

export default defineConfig({
  // GitHub Pages serves the site at https://<user>.github.io/<repository>/
  site: 'https://um00.github.io',
  base: '/Solar_System_Simulator',
  vite: {
    resolve: {
      // The demo reuses the app's own drawing code from ../web/ (bodies.js, camera.js,
      // trails.js, looks.js). Those files say  import 'three' : point that at this
      // folder's copy, so both share ONE Three.js (the same pinned version as the app).
      alias: [{ find: /^three$/, replacement: fileURLToPath(new URL('./node_modules/three/build/three.module.js', import.meta.url)) }],
    },
    server: { fs: { allow: ['..'] } },
    // Three.js is ~500 KB (130 KB compressed): expected for a 3D library, so don't warn about it.
    build: { chunkSizeWarningLimit: 600 },
  },
});

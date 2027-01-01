# LLM Viewer web client

The viewer uses browser ES modules, native SVG and CSS. It has no runtime or build dependencies beyond Node.js 20+ for the local tools.

Start the Python API on port 5050. From this directory:

```sh
npm ci
npm run dev
```

Open http://127.0.0.1:5173. Set `PORT` to change the local port or `API_ORIGIN` to point the development proxy at another local HTTP server. Reload after editing.

`npm run build` copies only the browser assets into `dist/`. Use `npm run preview` for a local check. In production, serve that directory and the Python `/api/` routes on the same origin.

Shared links store the active estimate's inputs in the URL fragment. Anyone with a link can read those settings, including custom device specs.

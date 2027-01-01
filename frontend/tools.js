import { createServer, request } from 'node:http'
import { cpSync, readFile, rmSync } from 'node:fs'

const assets = ['index.html', 'mark.svg', 'src/style.css', 'src/app.js', 'src/charts.js']
const command = process.argv[2]
const api = new URL(process.env.API_ORIGIN || 'http://127.0.0.1:5050')
const port = Number(process.env.PORT || 5173)

if (command === 'build') {
  rmSync('dist', { recursive: true, force: true })
  for (const file of assets) cpSync(file, 'dist/' + file)
  console.log('Built the viewer in frontend/dist/')
} else {
  const types = { html: 'text/html', svg: 'image/svg+xml', css: 'text/css', js: 'text/javascript' }
  createServer((req, res) => {
    const path = req.url.split('?')[0]
    if (path === '/api/catalog' || path === '/api/analyze') {
      const proxy = request(new URL(path, api), {
        method: req.method, headers: { 'content-type': 'application/json' }
      }, response => {
        res.writeHead(response.statusCode, { 'content-type': 'application/json' })
        response.pipe(res)
      })
      proxy.on('error', () => {
        res.writeHead(502, { 'content-type': 'application/json' })
        res.end(JSON.stringify({ error: 'Start the analysis API at ' + api.origin + ' and try again.' }))
      })
      req.pipe(proxy)
      return
    }
    const file = path === '/' ? 'index.html' : path.slice(1)
    if (!assets.includes(file)) return res.writeHead(404).end()
    readFile((command === 'preview' ? 'dist/' : '') + file, (error, content) => {
      if (error) return res.writeHead(404).end()
      res.writeHead(200, {
        'content-type': types[file.split('.').pop()] + '; charset=utf-8', 'cache-control': 'no-cache'
      })
      res.end(content)
    })
  }).listen(port, '127.0.0.1', () => console.log('Viewer: http://127.0.0.1:' + port))
}

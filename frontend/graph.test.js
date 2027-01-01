import test from 'node:test'
import assert from 'node:assert/strict'
import {layout, network, networkBlocks} from './src/charts.js'

function op(name, ...inputs) {
  return {name, inputs, seconds:1, flops:8, bytes:2, bound:'compute'}
}

test('Interleaved layer groups expand in execution order, never in group order', () => {
  const layers = [
    {name:'Input', kind:'embedding', count:1, ops:[op('Embed')]},
    {name:'1 · Full', kind:'full', positions:[1,3], ops:[op('Query')]},
    {name:'2 · MLA', kind:'mla', positions:[2,4], ops:[op('Query')]},
    {name:'Output', kind:'output', count:1, ops:[op('LM head')]}
  ]
  const blocks = networkBlocks(layers)
  assert.deepEqual(blocks.map(b => b.group), [0, 1, 2, 1, 2, 3])
  assert.deepEqual(blocks.map(b => b.name), ['Input','Block 1','Block 2','Block 3','Block 4','Output'])
  for (const width of [320, 1024, 1400]) {
    const svg = network(blocks, width)
    assert.equal(svg.match(/data-block=/g).length, 6)
    assert.equal(svg.match(/marker-end=/g).length, 5)
  }
})

test('Bypass edges reserve distinct lanes and ports outside the intervening operator', () => {
  const {nodes, edges, height} = layout([
    op('Norm'), op('Query','Norm'), op('Key','Norm'), op('Index','Norm'),
    op('Select','Index'), op('Attention','Query','Key','Select')
  ])
  const long = edges.filter(edge => edge.via.length)
  const select = nodes.find(node => node.op.name === 'Select')
  assert.equal(long.length, 2)
  assert.notEqual(long[0].via[0].y, long[1].via[0].y)
  for (const edge of long) {
    assert.ok(Math.abs(edge.via[0].y - select.y) > height / 2)
  }
  const ports = edges.map(edge => edge.d.match(/^M[\d.]+ [\d.]+/)[0])
  assert.equal(new Set(ports).size, ports.length)
  const targets = nodes.at(-1).incoming.map(edge => edge.d.split(' ').at(-1))
  assert.equal(new Set(targets).size, 3)
})

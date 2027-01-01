import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import test from 'node:test'
import {filterPresets, groupVariants} from './src/picker.js'

const catalog = name => JSON.parse(readFileSync(new URL('../' + name + '.json', import.meta.url), 'utf8'))
const devices = catalog('devices')
const models = catalog('models')

test('Search across punctuation, vendors and full model IDs', () => {
  assert.equal(filterPresets(models, 'Alibaba', 'qWeN4 35B')[0].id, 'Qwen/Qwen4-35B-A3B')
  assert.equal(filterPresets(models, 'Meta', 'Qwen4 35B').length, 0)
  assert.equal(filterPresets(models, '', 'meta-llama/llama-3.1-70b-instruct').length, 1)
  assert.equal(filterPresets(devices, '', 'RTX5090 32 gb')[0].id, 'nvidia_RTX5090')
})

test('Filter devices by class and exact memory without matching larger capacities', () => {
  const small = filterPresets(devices, '', '8GB')
  assert.ok(small.length > 0)
  assert.ok(small.every(item => item.memory_gb === 8))
  assert.deepEqual(filterPresets(devices, '', '8 GB'), small)
  assert.equal(filterPresets(devices, 'Apple', 'M4 Max 128GB', 'Consumer').length, 1)
  assert.equal(filterPresets(devices, 'Intel', 'Max 1550', 'Consumer').length, 0)
  assert.equal(filterPresets(devices, 'Intel', 'Max 1550', 'Server').length, 1)
  assert.equal(filterPresets(devices, 'Intel', 'Arc', 'Server').length, 0)
})


test('Group models by total parameters, not active parameters', () => {
  const sizes = ['<10B', '10–100B', '100B–1T', '>1T']
  const items = [9e9, 10e9, 99e9, 100e9, 1e12, 1.01e12].map(params => ({
    params, active_params: 1e9, name: 'Mixture', vendor: 'Example'
  }))
  const bySize = sizes.map(size => filterPresets(items, 'Example', 'mix', size))
  assert.deepEqual(bySize.map(items => items.length), [1, 2, 2, 1])
  assert.deepEqual(bySize.flat(), items)
})

test('Hardware series keep each profile selectable after a capacity or version search', () => {
  const search = text => groupVariants(filterPresets(devices, 'NVIDIA', text))
  const h100 = search('H100')
  assert.equal(h100.length, 1)
  assert.deepEqual(new Set(h100[0].map(item => item.id)),
    new Set(['nvidia_H100_NVL', 'nvidia_H100_SXM', 'nvidia_H100_PCIe']))
  assert.equal(search('H100 80 GB')[0].length, 2)
  assert.equal(search('H100 PCIe 80 GB')[0][0].id, 'nvidia_H100_PCIe')
  assert.equal(search('RTX PRO 6000 300 W')[0][0].id, 'nvidia_RTX_PRO_6000_MaxQ')
  assert.deepEqual(search('H100 NVL 80 GB'), [])
})

test('A common label never merges vendors, standalone products or model checkpoints', () => {
  const entries = [
    {id:'a', vendor:'One', series:'Max', variant:'16 GB'},
    {id:'b', vendor:'Two', series:'Max', variant:'8 GB'},
    {id:'c', vendor:'One', name:'Max'},
    {id:'d', vendor:'One', series:'Max', variant:'32 GB'},
    {id:'e', vendor:'One', name:'Max'}
  ]
  assert.deepEqual(groupVariants(entries).map(g => g.map(x => x.id)), [['a','d'], ['b'], ['c'], ['e']])
  assert.equal(groupVariants(models).length, models.length)
})

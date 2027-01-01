import assert from 'node:assert/strict'
import test from 'node:test'
import { memoryAdvice, precisionCode } from './src/charts.js'

const settings = {batch:1, w_bits:8, kv_bits:16, flash:true}
const summary = {
  memory:35786735136, capacity:32000000000, weights:34587117568,
  metadata:540423712, cache:139100160, activations:520093696, max_batch:0
}

test('Offer 4-bit weights on a 32 GB RTX 5090 and clear the alert at capacity', () => {
  assert.deepEqual(memoryAdvice(summary, settings).change, {w_bits:4})
  assert.equal(memoryAdvice({...summary, memory:summary.capacity}, settings), null)
})

test('Prefer a smaller batch when the cache dominates memory', () => {
  const report = {...summary, weights:4e9, cache:30e9, max_batch:7}
  assert.deepEqual(memoryAdvice(report, {...settings, batch:8}).change, {batch:7})
})

test('Avoid suggesting weight changes that would still exceed capacity', () => {
  assert.equal(memoryAdvice({...summary, capacity:16e9}, settings).change, undefined)
  const report = {...summary, weights:12e9, cache:22e9}
  assert.deepEqual(memoryAdvice(report, {...settings, w_bits:4}).change, {kv_bits:8})
})


test('Show the actual three widths in weight, activation and cache order', () => {
  assert.equal(precisionCode({w_bits:4, a_bits:8, kv_bits:8}), 'W4A8KV8')
  assert.equal(precisionCode({w_bits:1.58, a_bits:6, kv_bits:5}), 'W1.58A6KV5')
})

test('Suggest a 4-bit cache when it fits exactly', () => {
  const report = {...summary, memory:6e9, capacity:5e9, weights:1e9, cache:5e9, activations:0, metadata:0}
  assert.deepEqual(memoryAdvice(report, {...settings, w_bits:4, kv_bits:5}).change, {kv_bits:4})
})

import assert from 'node:assert/strict'
import test from 'node:test'
import {reportCache} from './src/reports.js'

test('Overlapping requests share work and a sweep only sends unseen rows', async () => {
  const calls = []
  const reports = reportCache(async (path, payload) => {
    calls.push([path, payload])
    return payload
  })
  const one = {batch:1}
  const two = {batch:2}
  const three = {batch:3}
  const first = reports.one(one)
  const rows = [two, one, three, two]
  assert.deepEqual(await reports.many(rows), rows)
  assert.deepEqual(await first, one)
  assert.deepEqual(await reports.one({...two}), two)
  assert.deepEqual(calls, [['analyze', one], ['sweep', [two, three]]])
})

test('Retry a failed request and evict the least recently used result', async () => {
  let count = 0
  const reports = reportCache(async () => {
    if (++count === 1) throw new Error('offline')
    return count
  }, 2)
  await assert.rejects(reports.one({batch:1}), /offline/)
  assert.equal(await reports.one({batch:1}), 2)
  await reports.one({batch:2})
  await reports.one({batch:1})
  await reports.one({batch:3})
  assert.equal(reports.peek({batch:2}), undefined)
  assert.equal(reports.peek({batch:1}), 2)
})


test('Keep the original row number and isolate a failed sweep from single requests', async () => {
  const reports = reportCache(async (path, payload) => {
    if (path === 'sweep') throw new Error('Run 2: Invalid batch')
    return payload
  })
  await reports.one({batch:1})
  const sweep = reports.many([1, 4, 4, 65537].map(batch => ({batch})))
  const single = reports.one({batch:4})
  await assert.rejects(sweep, /Run 4: Invalid batch/)
  assert.deepEqual(await single, {batch:4})
})

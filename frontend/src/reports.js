// Keep complete traces in this tab only. A sweep and a single analysis share
// entries, so opening a point on a comparison chart can reuse its cached trace.
export function reportCache(api, capacity = 24) {
  const recent = new Map()
  const pending = new Map()
  const keyOf = config => JSON.stringify(config)

  function remember(key, report) {
    recent.delete(key)
    recent.set(key, report)
    if (recent.size > capacity) recent.delete(recent.keys().next().value)
    return report
  }

  async function many(configs) {
    const keys = configs.map(keyOf)
    const missing = new Map()
    const hits = keys.map((key, i) => {
      if (recent.has(key)) return remember(key, recent.get(key))
      if (pending.has(key)) return pending.get(key)
      missing.set(key, configs[i])
      return null
    })
    const local = new Map()
    if (missing.size === 1) {
      const [[key, config]] = missing
      const task = api('analyze', config).then(result => remember(key, result))
        .finally(() => pending.delete(key))
      pending.set(key, task)
      local.set(key, task)
    } else if (missing.size) {
      // Batch failures must not poison independent single requests.
      const unsent = [...missing.keys()]
      const batch = api('sweep', [...missing.values()]).then(results => {
        if (!Array.isArray(results) || results.length !== unsent.length) {
          throw new Error('Incomplete comparison. Please retry.')
        }
        return results
      }).catch(error => {
        const match = /^Run (\d+): (.*)$/.exec(error.message)
        if (!match) throw error
        const index = keys.indexOf(unsent[Number(match[1]) - 1])
        throw new Error(`Run ${index + 1}: ${match[2]}`)
      })
      unsent.forEach((key, i) => local.set(key, batch.then(results => remember(key, results[i]))))
    }
    return Promise.all(keys.map((key, i) => hits[i] || local.get(key)))
  }

  return {
    many,
    one: config => many([config]).then(([report]) => report),
    peek: config => recent.get(keyOf(config))
  }
}

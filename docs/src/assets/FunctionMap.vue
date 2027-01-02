<script setup>
import { computed, ref } from 'vue'

const props = defineProps({
  rows: { type: Array, required: true },
  rPackage: { type: String, required: true },
  juliaPackage: { type: String, required: true },
})
const query = ref('')
const coverage = ref('')
const labels = computed(() => Array.from(new Set(props.rows.map(row => row.status))))
const indexedRows = computed(() => props.rows.map(row => ({
  ...row,
  searchText: [row.r, row.rclass, row.julia, ...(row.cases ?? []).map(c => c.julia)]
    .join(' ').toLowerCase(),
})))
const visible = computed(() => {
  const words = query.value.trim().toLowerCase().split(/\s+/).filter(Boolean)
  return indexedRows.value.filter(row => (!coverage.value || row.status === coverage.value)
    && words.every(word => row.searchText.includes(word)))
})
function downloadTable() {
  const columns = ['r','rclass','julia','status','scope','tolerance','difference','evidence']
  const headings = ['R name','R class','Julia name','Coverage','Scope','Tolerance','Known difference','Evidence']
  const cell = value => {
    const text = Array.isArray(value) ? value.join(' | ') : String(value ?? '')
    return /[\t\n\r"]/.test(text) ? '"' + text.replaceAll('"', '""') + '"' : text
  }
  const tsv = [headings, ...props.rows.map(row => columns.map(col => row[col]))]
    .map(row => row.map(cell).join('\t')).join('\n') + '\n'
  const url = URL.createObjectURL(new Blob([tsv], { type: 'text/tab-separated-values;charset=utf-8' }))
  const link = document.createElement('a')
  link.href = url
  link.download = props.rPackage.toLowerCase() + '-function-map.tsv'
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}
</script>

<template>
  <div class="function-map">
    <div class="controls">
      <label>Search R or Julia names
        <input v-model="query" type="search" placeholder="e.g. predict or confint">
      </label>
      <label>Coverage
        <select v-model="coverage">
          <option value="">All coverage</option>
          <option v-for="label in labels" :key="label">{{ label }}</option>
        </select>
      </label>
      <button type="button" @click="downloadTable">Download TSV</button>
    </div>
    <p class="row-count" role="status">{{ visible.length }} of {{ rows.length }} entries</p>
    <p v-if="!visible.length">No matching entries.</p>
    <table v-else class="map-table" aria-label="R and Julia function counterparts">
      <thead><tr>
        <th scope="col">R · {{ rPackage }}</th><th scope="col">Julia · {{ juliaPackage }}</th>
        <th scope="col">Coverage</th><th scope="col">Scope and evidence</th>
      </tr></thead>
      <tbody>
        <tr v-for="row in visible" :key="row.r + ':' + row.rclass">
          <td><code>{{ row.r }}</code><small v-if="row.rclass">{{ row.rclass }}</small></td>
          <td><code v-if="row.julia">{{ row.julia }}</code><small v-else>No Julia call recorded</small></td>
          <td><span class="status" :class="{ pending: row.status.includes('next version') }">{{ row.status }}</span></td>
          <td>
            <details>
              <summary>{{ row.scope || 'View evidence' }}</summary>
              <p v-if="row.tolerance"><strong>Tolerance</strong><br>{{ row.tolerance }}</p>
              <p v-if="row.difference"><strong>Known difference</strong><br>{{ row.difference }}</p>
              <ul v-if="row.links?.length">
                <li v-for="link in row.links" :key="link.url"><a :href="link.url">{{ link.label }}</a></li>
              </ul>
              <template v-if="row.cases?.length">
                <div v-for="(c, i) in row.cases" :key="i" class="case">
                  <strong>{{ c.status }}</strong>
                  <p><code>{{ c.julia }}</code><br>{{ c.scope }}</p>
                  <p v-if="c.evidence.length">Test files (names only):</p>
                  <ul><li v-for="(path, j) in c.evidence" :key="j"><code>{{ path }}</code></li></ul>
                </div>
              </template>
              <ul v-else-if="row.evidence?.length">
                <li v-for="(path, j) in row.evidence" :key="j"><code>{{ path }}</code></li>
              </ul>
            </details>
          </td>
        </tr>
      </tbody>
    </table>
  </div>
</template>

<style scoped>
.function-map { --edge: var(--vp-c-divider, #d6e2e6); overflow-wrap: anywhere; }
.controls { display: grid; grid-template-columns: minmax(10rem, 1fr) minmax(8rem, 12rem) auto; gap: .65rem; align-items: end; }
.controls label { display: grid; gap: .25rem; font-size: .88rem; font-weight: 600; }
.controls input, .controls select, .controls button { min-height: 2.55rem; padding: .42rem .64rem; border: 1px solid var(--edge); border-radius: .35rem; color: var(--vp-c-text-1); background: var(--vp-c-bg); font: inherit; min-width: 0; }
.controls button { cursor: pointer; white-space: nowrap; }
.controls :focus-visible, summary:focus-visible { outline: 2px solid var(--vp-c-brand-1); outline-offset: 2px; }
.row-count, small { color: var(--vp-c-text-2); font-size: .83rem; }
small { display: block; margin-top: .2rem; line-height: 1.25; }
.map-table { display: table; width: 100%; table-layout: fixed; margin-top: .55rem; }
th { text-align: left; }
td, th { padding: .55rem .65rem; vertical-align: top; }
th:nth-child(1), th:nth-child(2) { width: 23%; }
th:nth-child(3) { width: 18%; }
.status { display: inline-block; padding: .15rem .4rem; border-radius: .3rem; background: var(--vp-c-bg-soft); font-size: .79rem; line-height: 1.35; }
.status.pending { border: 1px solid var(--vp-c-warning-1, #9a6700); background: var(--vp-c-warning-soft, #fff3cd); font-weight: 600; }
summary { cursor: pointer; color: var(--vp-c-brand-1); font-size: .87rem; }
details p, details ul { margin: .45em 0; font-size: .86rem; }
.case + .case { padding-top: .5rem; margin-top: .5rem; border-top: 1px solid var(--edge); }
@media (max-width: 720px) {
  .controls { grid-template-columns: 1fr 1fr; }
  .controls label:first-child { grid-column: 1 / -1; }
  .map-table, .map-table thead, .map-table tbody { display: block; }
  .map-table tr { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); }
  .map-table th:nth-child(n) { width: auto; }
  .map-table th:nth-child(n+3) { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); padding: 0; border: 0; }
  .map-table td:nth-child(n+3) { grid-column: 1 / -1; }
  .map-table td, .map-table th { min-width: 0; padding: .38rem .5rem; }
}
</style>

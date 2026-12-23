import { defineStore } from 'pinia'
import { computed, ref } from 'vue'
import * as api from '../api'

export const useDocumentsStore = defineStore('documents', () => {
  const documents = ref([])
  const selected = ref([])
  const status = ref({ ai: false, search: 'keywords', max_file_mb: 100, file_types: [] })
  const uploading = ref(false)
  const error = ref('')

  const samples = computed(() => documents.value.filter((d) => d.sample))
  const own = computed(() => documents.value.filter((d) => !d.sample))
  const samplesSelected = computed(() => samples.value.some((d) => selected.value.includes(d.id)))

  async function run(task) {
    error.value = ''
    try {
      await task()
    } catch (e) {
      error.value = e.message
    }
  }

  let timer = 0
  // While files are being read, check their progress every 1.5 seconds.
  async function refresh() {
    clearTimeout(timer)
    documents.value = await api.getDocuments()
    const failed = documents.value.filter((d) => d.status === 'failed').map((d) => d.id)
    selected.value = selected.value.filter((id) => !failed.includes(id))
    if (documents.value.some((d) => d.status === 'processing')) {
      timer = setTimeout(() => refresh().catch(() => {}), 1500)
    }
  }

  const load = () =>
    run(async () => {
      status.value = await api.getStatus()
      await refresh()
      selected.value = (own.value.length ? own.value : samples.value).filter((d) => d.status !== 'failed').map((d) => d.id)
    })

  const upload = (files) =>
    run(async () => {
      uploading.value = true
      try {
        for (const file of files) {
          if (file.size > status.value.max_file_mb * 1024 * 1024) {
            throw new Error(`${file.name} is larger than ${status.value.max_file_mb} MB.`)
          }
          const { id } = await api.uploadDocument(file)
          // Your own files replace the samples, so answers never mix the two.
          const sampleIds = samples.value.map((d) => d.id)
          selected.value = [...selected.value.filter((s) => !sampleIds.includes(s)), id]
        }
      } finally {
        uploading.value = false
        await refresh()
      }
    })

  const remove = (id) =>
    run(async () => {
      await api.deleteDocument(id)
      documents.value = documents.value.filter((d) => d.id !== id)
      selected.value = selected.value.filter((s) => s !== id)
    })

  const canAsk = computed(() => documents.value.some((d) => d.status === 'ready' && selected.value.includes(d.id)))

  return { canAsk, documents, selected, status, uploading, error, samples, own, samplesSelected, load, upload, remove }
})

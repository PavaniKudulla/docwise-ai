<script setup>
import { mdiDeleteOutline, mdiFileUploadOutline } from '@mdi/js'
import { ref } from 'vue'
import { useDocumentsStore } from '../stores/documents'
import DocumentRow from './DocumentRow.vue'

const store = useDocumentsStore()
const input = ref(null)
const dragging = ref(false)

function send(files) {
  dragging.value = false
  if (files.length) store.upload([...files])
}
function onPick(event) {
  send(event.target.files)
  event.target.value = ''
}
</script>

<template>
  <section class="panel" :class="{ dragging }" aria-label="Documents"
    @dragover.prevent="dragging = true" @dragleave.self="dragging = false" @drop.prevent="send($event.dataTransfer.files)">
    <v-btn color="primary" block size="large" flat :prepend-icon="mdiFileUploadOutline" :loading="store.uploading" @click="input.click()">
      Add documents
    </v-btn>
    <input ref="input" type="file" multiple hidden :accept="store.status.file_types.join()" @change="onPick" />
    <p class="hint">PDF, Word, PowerPoint, Excel, web pages, text, pictures, audio and video, up to {{ store.status.max_file_mb }} MB.</p>
    <v-alert v-if="store.error" type="error" variant="tonal" density="compact" class="mb-4" role="alert">{{ store.error }}</v-alert>

    <template v-if="store.own.length">
      <h2>Your documents</h2>
      <DocumentRow v-for="d in store.own" :key="d.id" v-model="store.selected" :document="d">
        <v-btn :icon="mdiDeleteOutline" variant="text" size="small" :aria-label="`Remove ${d.name}`" @click="store.remove(d.id)" />
      </DocumentRow>
    </template>
    <template v-if="store.samples.length">
      <h2>Sample shop policies</h2>
      <DocumentRow v-for="d in store.samples" :key="d.id" v-model="store.selected" :document="d" />
    </template>
  </section>
</template>

<style scoped>
.panel { padding: 20px 16px; min-height: 100%; }
.dragging { background: #fff8cf; }
.hint { color: var(--muted); font-size: 0.875rem; margin: 10px 0 20px; }
h2 { font-size: 1rem; font-weight: 650; margin: 20px 0 4px; }
</style>

<script setup>
import { mdiClose } from '@mdi/js'
import { computed } from 'vue'
import SourcePicture from './SourcePicture.vue'

const props = defineProps({ source: { type: Object, required: true } })
defineEmits(['close'])

const pieces = computed(() => {
  const { text, highlight } = props.source
  const start = text.indexOf(highlight)
  return start < 0 ? [text, '', ''] : [text.slice(0, start), highlight, text.slice(start + highlight.length)]
})
</script>

<template>
  <section class="source" aria-label="Source passage" aria-live="polite">
    <header>
      <div>
        <h2>{{ source.document }}</h2>
        <p v-if="source.place">{{ source.place }}</p>
      </div>
      <v-btn :icon="mdiClose" variant="text" size="small" aria-label="Close source" @click="$emit('close')" />
    </header>
    <SourcePicture v-if="source.picture_id" :id="source.picture_id" :alt="`Picture from ${source.document}`" class="picture" />
    <h3 v-if="source.heading">{{ source.heading }}</h3>
    <p class="passage">{{ pieces[0] }}<mark v-if="pieces[1]">{{ pieces[1] }}</mark>{{ pieces[2] }}</p>
  </section>
</template>

<style scoped>
.source { padding: 20px 24px 32px; }
header { display: flex; justify-content: space-between; gap: 12px; margin-bottom: 24px; color: var(--muted); }
h2 { font-size: 0.95rem; font-weight: 500; overflow-wrap: anywhere; }
h3 { font-size: 1.25rem; font-weight: 650; margin-bottom: 10px; }
.picture { margin-bottom: 20px; border-radius: 8px; border: 1px solid var(--line); }
.passage { white-space: pre-line; font-size: 1.0625rem; line-height: 1.75; overflow-wrap: anywhere; }
</style>

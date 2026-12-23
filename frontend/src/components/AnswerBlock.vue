<script setup>
import { computed } from 'vue'
import AnswerText from './AnswerText.vue'
import SourcePicture from './SourcePicture.vue'

const props = defineProps({ message: { type: Object, required: true }, openNumber: { type: Number, default: 0 } })
defineEmits(['open', 'picture', 'closest'])

// Source numbers are only final after the check, so leave them out of the draft.
const draft = computed(() => props.message.draft.replace(/\s*\[\d*(\]|$)/g, ''))
const documentNames = computed(() => [...new Set(props.message.result.sources.map((s) => s.document))].join(', '))
const note = computed(() => {
  const { mode, checked } = props.message.result
  if (mode === 'summary') return 'AI summary of the whole document. Ask about a detail to see its source.'
  if (mode === 'outline') return 'Taken from the text of the document, without an AI summary.'
  if (mode === 'quote') return `Exact quote from ${documentNames.value}`
  return `Based on ${documentNames.value}${checked === false ? '. The second check did not work this time, so compare it with the source.' : ''}`
})
const steps = computed(() => {
  const t = props.message.result.timings
  return [['Understanding', t.understand_ms], ['Searching', t.search_ms + t.rerank_ms], ['Answering', t.answer_ms], ['Checking', t.check_ms]]
    .filter(([, ms]) => ms >= 1)
    .map(([name, ms]) => `${name} ${ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`}`)
    .join(', ')
})
</script>

<template>
  <article>
    <h2>{{ message.question }}</h2>
    <p v-if="message.error" class="problem" role="alert">{{ message.error }}</p>
    <template v-else-if="!message.result">
      <AnswerText v-if="draft" :text="draft" class="draft" />
      <p class="muted" role="status">{{ message.step || 'Searching your documents…' }}</p>
    </template>
    <template v-else-if="message.result.found">
      <AnswerText :text="message.result.answer" :open-number="openNumber" @open="$emit('open', $event)" />
      <p class="muted">{{ note }}</p>
    </template>
    <div v-else class="missing">
      <p><strong>{{ message.result.closest ? 'No clear answer found.' : "The selected documents don't answer this." }}</strong></p>
      <p v-if="message.result.pictures.length">These pictures look related.</p>
      <template v-else-if="message.result.closest">
        <p>The closest passage says: “{{ message.result.closest.highlight }}”</p>
        <v-btn variant="tonal" color="primary" class="mt-3" @click="$emit('closest')">Read the passage</v-btn>
      </template>
      <p v-else>Try different words, or add a document that covers it.</p>
    </div>
    <div v-if="message.result?.pictures.length" class="pictures">
      <button v-for="p in message.result.pictures" :key="p.id" type="button" :aria-label="`Open picture from ${p.document}`" @click="$emit('picture', p)">
        <SourcePicture :id="p.id" :alt="`Picture from ${p.document}`" />
      </button>
    </div>
    <p v-if="message.result?.problem" class="notice" role="status">
      <strong>The AI could not {{ message.result.mode === 'outline' ? 'write a summary' : 'answer this' }}:</strong> {{ message.result.problem }}.
      {{ message.result.found ? 'The text above comes straight from the document.' : '' }}
    </p>
    <p v-if="message.result?.searched" class="muted small">Understood as: “{{ message.result.searched }}”</p>
    <p v-if="message.result && steps" class="muted small">{{ steps }}</p>
  </article>
</template>

<style scoped>
article { padding: 24px 0; }
article + article { border-top: 1px solid #cbd6d4; }
h2 { font-size: 1.05rem; font-weight: 500; color: var(--muted); margin-bottom: 8px; overflow-wrap: anywhere; }
.muted { color: var(--muted); margin-top: 10px; font-size: 0.95rem; overflow-wrap: anywhere; }
.draft { color: var(--muted); }
.small { font-size: 0.85rem; }
.problem { color: rgb(var(--v-theme-error)); }
.missing { background: #fff; border-radius: 12px; padding: 16px 18px; }
.notice { background: #fff; border-left: 4px solid rgb(var(--v-theme-error)); border-radius: 8px; padding: 12px 16px; margin-top: 14px; }
.pictures { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 14px; }
.pictures button { height: 110px; padding: 0; border-radius: 10px; overflow: hidden; background: #fff; cursor: pointer; border: 0; }
.pictures :deep(img) { height: 100%; width: auto; }
</style>

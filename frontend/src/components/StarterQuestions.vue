<script setup>
defineProps({ showSamples: Boolean })
defineEmits(['ask'])
const questions = ['What are these documents about?', 'How long do refunds to cards take?', 'Can I return earbuds?', 'Does the warranty cover water damage?']
</script>

<template>
  <div class="start">
    <h1>Ask your documents. See the sentence that proves the answer.</h1>
    <template v-if="showSamples">
      <p>Try it on the sample shop policies:</p>
      <div class="questions">
        <v-btn v-for="q in questions" :key="q" variant="flat" color="surface" size="large" @click="$emit('ask', q)">{{ q }}</v-btn>
      </div>
    </template>
    <p v-else>Type a question below about the documents you selected.</p>
  </div>
</template>

<style scoped>
.start { margin: auto 0; padding: 32px 0; }
h1 { font-size: clamp(1.9rem, 4.2vw, 3rem); line-height: 1.12; font-weight: 650; letter-spacing: -0.02em; max-width: 17em; text-wrap: balance; }
p { margin: 24px 0 12px; font-size: 1.05rem; }
.questions { display: flex; flex-direction: column; align-items: flex-start; gap: 8px; }
.questions :deep(.v-btn) { max-width: 100%; height: auto; min-height: 48px; padding-block: 10px; }
.questions :deep(.v-btn__content) { white-space: normal; text-align: left; }
</style>

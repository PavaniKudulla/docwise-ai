<script setup>
import { computed } from 'vue'
import { answerBlocks } from '../answerText'
import AnswerLine from './AnswerLine.vue'

const props = defineProps({ text: { type: String, required: true }, openNumber: { type: Number, default: 0 } })
defineEmits(['open'])
const blocks = computed(() => answerBlocks(props.text))
</script>

<template>
  <div class="text" :class="{ long: text.length > 220 }">
    <template v-for="(block, i) in blocks" :key="i">
      <p v-if="block.type === 'p'"><AnswerLine :pieces="block.items[0]" :open-number="openNumber" @open="$emit('open', $event)" /></p>
      <component :is="block.type" v-else :start="block.type === 'ol' ? block.start : undefined">
        <li v-for="(item, n) in block.items" :key="n"><AnswerLine :pieces="item" :open-number="openNumber" @open="$emit('open', $event)" /></li>
      </component>
    </template>
  </div>
</template>

<style scoped>
.text { font-size: 1.375rem; line-height: 1.5; overflow-wrap: anywhere; }
.long { font-size: 1.125rem; line-height: 1.65; }
.text > * + * { margin-top: 14px; }
ul, ol { padding-left: 1.3em; }
li + li { margin-top: 10px; }
li::marker { color: rgb(var(--v-theme-primary)); }
</style>
